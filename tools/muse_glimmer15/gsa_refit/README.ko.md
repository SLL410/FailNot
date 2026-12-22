# Glimmer 1.5 30B GSA 어댑터 재적합

공식 INT4 또는 NVFP4 본체를 동결하고 13개 Global 층에서 키 사영과 쿼리 사영을 함께 구한다. 두 층 앞의 잔차를 대상 층의 RMSNorm으로 정규화한 X와 실제 Q, K를 사용한다. KV 형식마다 별도의 디렉터리를 만든다. 기존 인덱스 캐시는 어댑터를 교체할 때 다시 생성한다.

## 입력과 실행

Python 3.11 이상, NumPy, SciPy, safetensors와 PyTorch가 필요하다. NVFP4 내보내기와 재검증에는 BlackwellXceed-Dense의 GSA4 코덱이 필요하다. 해당 체크아웃의 fit_gsa_nvfp4_native.py가 있는 폴더를 --bxd-tools로 지정할 수 있다. 기본 경로는 third_party/BlackwellXceed-Dense/tools/blackwell이다.

아래 명령은 저장소 루트에서 실행한다. 입력 팩의 roster.csv에는 partition, context_group, tape, tape_sha256, language 열이 있어야 한다. inputs44 아래의 tape 경로는 little-endian uint32 토큰열이다. capture.py는 dev32의 서로 다른 32개 문서만 순서대로 읽어 적합 24개, 선택 4개, 결과 보고 4개로 나눈다. 기존 V3도 dev32를 사용했으므로 독립 블라인드 성적으로 해석할 수 없다.

~~~powershell
$tool = 'tools/muse_glimmer15/gsa_refit'
$env:OPENBLAS_NUM_THREADS = '5'
python "$tool/capture.py" --model int4 --kv int8 --inputs paired44 --weights Muse-Glimmer-1.5-30B-INT4 --out int4_rows
python "$tool/fit.py" --model int4 --kv int8 --manifest int4_rows/manifest.json --v2 v2.safetensors --v3 v3_g2_r256_q4q8.safetensors --out int4_fit
python "$tool/audit.py" --manifest int4_rows/manifest.json --candidate int4_fit --v2 v2.safetensors --v3 v3_g2_r256_q4q8.safetensors
python "$tool/capture.py" --model nvfp4 --kv int8 --inputs paired44 --weights Muse-Glimmer-1.5-30B-NVFP4 --out nv_rows
python "$tool/fit.py" --model nvfp4 --kv int8 --manifest nv_rows/manifest.json --base-gsa4 v3_ref.gsa4 --out nv_fit
python "$tool/audit.py" --manifest nv_rows/manifest.json --candidate nv_fit --base-gsa4 v3_ref.gsa4
python "$tool/test_refit.py" -v
~~~

capture.py는 기본 512토큰 구간을 문서별로 독립 처리한다. INT4는 256개 단위 fractional offset과 토큰별 INT8 활성값을 쓴다. NVFP4는 Blackwell 모드 1의 FFN 한 항, 어텐션 두 항을 PyTorch로 모사한다. 선택한 KV 형식은 모든 층에 적용한다. 실제 엔진과 반올림, 누산 및 커널 경로가 다를 수 있다. FP16 KV 실험은 capture와 fit 모두 --kv fp16으로 별도 실행한다.

Blackwell의 dense bxd-gsa-native-v2 덤프도 읽을 수 있다. manifest.json에 model=nvfp4, kv=int8 또는 fp16, source=bxd-gsa-native-v2를 기록하고 shards 배열에 각 문서의 path, source_group, split(train/val/test)을 넣는다. fit에 --model-sha로 모델 파일의 SHA-256을 전달한다. 각 디렉터리에 meta.txt와 전역층 순번 0~12별 x_g0.f16, q_g0.f32, k_g0.f32 등의 파일이 필요하다. 이 경로에서는 캐시 저장 전 K를 지정한 KV 형식으로 변환한다.

## 평가 범위

두 공분산에 2% 대각 정규화를 적용해 64차원 Joint-SVD를 구한다. Ridge RRR의 rank는 256이다. 저장 정밀도로 내린 down을 통해 다시 계산한 중간값으로 up을 재적합한다. 검증 문서에서 기존 조합, 전체 재적합, 기존 down 고정 후보를 층별로 선택한다. INT4의 indexer.safetensors와 rrr.safetensors는 한 쌍이다. NVFP4는 glimmer15_nvfp4.gsa4 단일 파일이다. 본체와 어댑터는 각각 원본과 같은 정밀도 경로에서 비교한다.

report.json의 두 오차는 마지막 64개 쿼리와 각 과거 키의 원래 128차원 내적을 기준으로 계산한다. 각 쿼리의 점수 차이에서 평균을 빼고 128의 제곱근으로 나눈 뒤 문서와 층별 MSE를 평균해 제곱근을 취한다. 첫 값은 실제 Q 사영, 둘째는 G2 예측이다.

retrieval.json은 512토큰에서 앞 32개와 끝 64개를 제외한 416개 키를 B4 104개로 묶는다. KV 헤드별 16개 쿼리 헤드의 확률 평균으로 13개 블록을 골라 416개 키 안에서 확보한 원본 확률 질량을 측정한다. 이 진단은 투영된 키를 부동소수점으로 사용한다. 실제 B32 프리필 라우팅, 런타임 키 양자화, 캐시 교체, 최종 로짓 KLD와 장문 생성 품질은 별도로 검증해야 한다.
