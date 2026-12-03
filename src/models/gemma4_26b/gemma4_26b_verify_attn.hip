#include "g4/models/gemma4_26b_verify_attn.hpp"
#include "g4/gpu_arch.hpp"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace g4::gpu::m26b::attn_common {

constexpr double kInvTwoPi = 0.15915494309189533577;
constexpr double kTwoPi    = 6.28318530717958647692;

__device__ __forceinline__ float wave_sum_32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float wave_max_32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

__device__ __forceinline__ float subwave_max_8(float v) {
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ float subwave_max_4(float v) {
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

// High-precision range-reduced sin/cos for positions up to 262144+.
// Avoids FP64 libm floor() for lower VGPR usage; exact for turns < 2^32.
__device__ __forceinline__ void rope_sincos_fast_exact(uint32_t pos, double inv_2pi_omega,
                                                       float& sn, float& cs) {
    const double turns = double(pos) * inv_2pi_omega;
    const double whole = double(static_cast<uint32_t>(turns));
    const float rad = float((turns - whole) * kTwoPi);
    __sincosf(rad, &sn, &cs);
}

// Exact FP64 precomputed RoPE inverse-frequency tables: (1 / (2*pi)) * base^(-2*j/dim).
// Static __constant__ initialization requires no hipMemcpyToSymbol and is 100% HIP-Graph safe.
[[maybe_unused]] __device__ __constant__ double kLocalInv2PiOmega256[128] = {
    1.59154943091895346e-01, 1.48105140217075160e-01, 1.37822502603982849e-01, 1.28253767534227098e-01,
    1.19349370211248862e-01, 1.11063187021156071e-01, 1.03352296618434064e-01, 9.61767575989878193e-02,
    8.94994016088910133e-02, 8.32856408171725043e-02, 7.75032887553740585e-02, 7.21223935958522216e-02,
    6.71150830052272551e-02, 6.24554197693404853e-02, 5.81192674418762462e-02, 5.40841653207257828e-02,
    5.03292121044870353e-02, 4.68349576264562098e-02, 4.35833021053073297e-02, 4.05574023905914890e-02,
    3.77415847174197711e-02, 3.51212635184104532e-02, 3.26828658723569976e-02, 3.04137611982708556e-02,
    2.83021958306233987e-02, 2.63372321368952299e-02, 2.45086918620698521e-02, 2.28071034066034510e-02,
    2.12236527647776604e-02, 1.97501378693023949e-02, 1.83789261056796667e-02, 1.71029147762584502e-02,
    1.59154943091895339e-02, 1.48105140217075146e-02, 1.37822502603982839e-02, 1.28253767534227091e-02,
    1.19349370211248862e-02, 1.11063187021156074e-02, 1.03352296618434061e-02, 9.61767575989878193e-03,
    8.94994016088910237e-03, 8.32856408171725113e-03, 7.75032887553740550e-03, 7.21223935958522321e-03,
    6.71150830052272534e-03, 6.24554197693404783e-03, 5.81192674418762410e-03, 5.40841653207257793e-03,
    5.03292121044870370e-03, 4.68349576264562133e-03, 4.35833021053073314e-03, 4.05574023905914873e-03,
    3.77415847174197719e-03, 3.51212635184104541e-03, 3.26828658723569932e-03, 3.04137611982708590e-03,
    2.83021958306233987e-03, 2.63372321368952281e-03, 2.45086918620698521e-03, 2.28071034066034458e-03,
    2.12236527647776622e-03, 1.97501378693023958e-03, 1.83789261056796667e-03, 1.71029147762584519e-03,
    1.59154943091895356e-03, 1.48105140217075150e-03, 1.37822502603982878e-03, 1.28253767534227086e-03,
    1.19349370211248849e-03, 1.11063187021156074e-03, 1.03352296618434048e-03, 9.61767575989878063e-04,
    8.94994016088910237e-04, 8.32856408171725026e-04, 7.75032887553740507e-04, 7.21223935958522277e-04,
    6.71150830052272599e-04, 6.24554197693404870e-04, 5.81192674418762388e-04, 5.40841653207257728e-04,
    5.03292121044870326e-04, 4.68349576264562176e-04, 4.35833021053073292e-04, 4.05574023905914862e-04,
    3.77415847174197741e-04, 3.51212635184104530e-04, 3.26828658723569922e-04, 3.04137611982708601e-04,
    2.83021958306233954e-04, 2.63372321368952336e-04, 2.45086918620698543e-04, 2.28071034066034463e-04,
    2.12236527647776605e-04, 1.97501378693023952e-04, 1.83789261056796662e-04, 1.71029147762584536e-04,
    1.59154943091895351e-04, 1.48105140217075139e-04, 1.37822502603982856e-04, 1.28253767534227086e-04,
    1.19349370211248862e-04, 1.11063187021156066e-04, 1.03352296618434061e-04, 9.61767575989878117e-05,
    8.94994016088910182e-05, 8.32856408171725053e-05, 7.75032887553740561e-05, 7.21223935958522250e-05,
    6.71150830052272545e-05, 6.24554197693404870e-05, 5.81192674418762388e-05, 5.40841653207257836e-05,
    5.03292121044870354e-05, 4.68349576264562068e-05, 4.35833021053073225e-05, 4.05574023905914808e-05,
    3.77415847174197768e-05, 3.51212635184104530e-05, 3.26828658723569989e-05, 3.04137611982708567e-05,
    2.83021958306233961e-05, 2.63372321368952322e-05, 2.45086918620698523e-05, 2.28071034066034470e-05,
    2.12236527647776592e-05, 1.97501378693023959e-05, 1.83789261056796682e-05, 1.71029147762584522e-05
};

[[maybe_unused]] __device__ __constant__ double kGlobalInv2PiOmega512[256] = {
    1.59154943091895346e-01, 1.50793503507327786e-01, 1.42871344478979007e-01, 1.35365387755177091e-01,
    1.28253767534227098e-01, 1.21515766766563713e-01, 1.15131756803364751e-01, 1.09083140215813224e-01,
    1.03352296618434064e-01, 9.79225313386816731e-02, 9.27780267832463285e-02, 8.79037963594034161e-02,
    8.32856408171725043e-02, 7.89101068851054965e-02, 7.47644480792045707e-02, 7.08365875708014126e-02,
    6.71150830052272551e-02, 6.35890931687857902e-02, 6.02483464069259247e-02, 5.70831107016124065e-02,
    5.40841653207257828e-02, 5.12427739569030344e-02, 4.85506592775688042e-02, 4.59999788120181996e-02,
    4.35833021053073297e-02, 4.12935890723978224e-02, 3.91241694894983241e-02, 3.70687235628585562e-02,
    3.51212635184104532e-02, 3.32761161586246842e-02, 3.15279063357683520e-02, 2.98715412934195262e-02,
    2.83021958306233987e-02, 2.68152982454713078e-02, 2.54065170171546492e-02, 2.40717481876966365e-02,
    2.28071034066034510e-02, 2.16088986036072246e-02, 2.04736432565032177e-02, 1.93980302228169421e-02,
    1.83789261056796667e-02, 1.74133621258468763e-02, 1.64985254732686638e-02, 1.56317511130181497e-02,
    1.48105140217075146e-02, 1.40324218317753758e-02, 1.32952078622173581e-02, 1.25967245154575257e-02,
    1.19349370211248862e-02, 1.13079175085098495e-02, 1.07138393904328902e-02, 1.01509720421649827e-02,
    9.61767575989878193e-03, 9.11239698408394111e-03, 8.63366377371158067e-03, 8.18008151836386622e-03,
    7.75032887553740550e-03, 7.34315392140533121e-03, 6.95737050380479047e-03, 6.59185478682560236e-03,
    6.24554197693404783e-03, 5.91742322109457732e-03, 5.60654266785325615e-03, 5.31199468282154020e-03,
    5.03292121044870370e-03, 4.76850927439744811e-03, 4.51798860924096206e-03, 4.28062941658226802e-03,
    4.05574023905914873e-03, 3.84266594604135581e-03, 3.64078582515219148e-03, 3.44951177405481086e-03,
    3.26828658723569932e-03, 3.09658233279451077e-03, 2.93389881451163424e-03, 2.77976211471331900e-03,
    2.63372321368952281e-03, 2.49535668164268132e-03, 2.36425943935687300e-03, 2.24004958397706422e-03,
    2.12236527647776622e-03, 2.01086368758016977e-03, 1.90521999904707693e-03, 1.80512645744627465e-03,
    1.71029147762584519e-03, 1.62043879328972501e-03, 1.53530665219902499e-03, 1.45464705365463943e-03,
    1.37822502603982878e-03, 1.30581794231816764e-03, 1.23721487149281860e-03, 1.17221596413784822e-03,
    1.11063187021156074e-03, 1.05228318745586853e-03, 9.96999938774813460e-04, 9.44621077069778274e-04,
    8.94994016088910237e-04, 8.47974185924062532e-04, 8.03424611860359210e-04, 7.61215515351517410e-04,
    7.21223935958522277e-04, 6.83333373150308231e-04, 6.47433446922971172e-04, 6.13419576248850642e-04,
    5.81192674418762388e-04, 5.50658860389877385e-04, 5.21729185298364399e-04, 4.94319373340094959e-04,
    4.68349576264562176e-04, 4.43744140766823151e-04, 4.20431388099849486e-04, 3.98343405265266771e-04,
    3.77415847174197741e-04, 3.57587749201875753e-04, 3.38801349589979263e-04, 3.21001921179321203e-04,
    3.04137611982708601e-04, 2.88159294133543602e-04, 2.73020420770131531e-04, 2.58676890438782931e-04,
    2.45086918620698543e-04, 2.32210916008379121e-04, 2.20011373176963118e-04, 2.08452751314525949e-04,
    1.97501378693023952e-04, 1.87125352578289923e-04, 1.77294446293331786e-04, 1.67980021164197701e-04,
    1.59154943091895351e-04, 1.50793503507327796e-04, 1.42871344478979014e-04, 1.35365387755177118e-04,
    1.28253767534227086e-04, 1.21515766766563713e-04, 1.15131756803364747e-04, 1.09083140215813216e-04,
    1.03352296618434061e-04, 9.79225313386816731e-05, 9.27780267832463141e-05, 8.79037963594033904e-05,
    8.32856408171725053e-05, 7.89101068851055044e-05, 7.47644480792045634e-05, 7.08365875708014185e-05,
    6.71150830052272545e-05, 6.35890931687857871e-05, 6.02483464069259269e-05, 5.70831107016124027e-05,
    5.40841653207257836e-05, 5.12427739569030303e-05, 4.85506592775687975e-05, 4.59999788120181975e-05,
    4.35833021053073225e-05, 4.12935890723978275e-05, 3.91241694894983301e-05, 3.70687235628585528e-05,
    3.51212635184104530e-05, 3.32761161586246819e-05, 3.15279063357683494e-05, 2.98715412934195269e-05,
    2.83021958306233961e-05, 2.68152982454713120e-05, 2.54065170171546479e-05, 2.40717481876966396e-05,
    2.28071034066034470e-05, 2.16088986036072252e-05, 2.04736432565032173e-05, 1.93980302228169414e-05,
    1.83789261056796682e-05, 1.74133621258468777e-05, 1.64985254732686645e-05, 1.56317511130181502e-05,
    1.48105140217075146e-05, 1.40324218317753737e-05, 1.32952078622173581e-05, 1.25967245154575241e-05,
    1.19349370211248859e-05, 1.13079175085098471e-05, 1.07138393904328887e-05, 1.01509720421649833e-05,
    9.61767575989878083e-06, 9.11239698408394039e-06, 8.63366377371158032e-06, 8.18008151836386663e-06,
    7.75032887553740595e-06, 7.34315392140533182e-06, 6.95737050380479048e-06, 6.59185478682560178e-06,
    6.24554197693404819e-06, 5.91742322109457688e-06, 5.60654266785325472e-06, 5.31199468282153991e-06,
    5.03292121044870404e-06, 4.76850927439744791e-06, 4.51798860924096251e-06, 4.28062941658226836e-06,
    4.05574023905914825e-06, 3.84266594604135596e-06, 3.64078582515219157e-06, 3.44951177405481056e-06,
    3.26828658723569989e-06, 3.09658233279451055e-06, 2.93389881451163386e-06, 2.77976211471331911e-06,
    2.63372321368952305e-06, 2.49535668164268133e-06, 2.36425943935687309e-06, 2.24004958397706407e-06,
    2.12236527647776600e-06, 2.01086368758016990e-06, 1.90521999904707704e-06, 1.80512645744627459e-06,
    1.71029147762584539e-06, 1.62043879328972485e-06, 1.53530665219902472e-06, 1.45464705365463928e-06,
    1.37822502603982848e-06, 1.30581794231816752e-06, 1.23721487149281863e-06, 1.17221596413784812e-06,
    1.11063187021156066e-06, 1.05228318745586865e-06, 9.96999938774813576e-07, 9.44621077069778296e-07,
    8.94994016088910301e-07, 8.47974185924062682e-07, 8.03424611860359238e-07, 7.61215515351517369e-07,
    7.21223935958522259e-07, 6.83333373150308139e-07, 6.47433446922971173e-07, 6.13419576248850756e-07,
    5.81192674418762439e-07, 5.50658860389877331e-07, 5.21729185298364400e-07, 4.94319373340094896e-07,
    4.68349576264562091e-07, 4.43744140766823121e-07, 4.20431388099849480e-07, 3.98343405265266760e-07,
    3.77415847174197696e-07, 3.57587749201875693e-07, 3.38801349589979319e-07, 3.21001921179321225e-07,
    3.04137611982708552e-07, 2.88159294133543626e-07, 2.73020420770131548e-07, 2.58676890438782951e-07,
    2.45086918620698514e-07, 2.32210916008379088e-07, 2.20011373176963130e-07, 2.08452751314525982e-07,
    1.97501378693023945e-07, 1.87125352578289943e-07, 1.77294446293331747e-07, 1.67980021164197704e-07
};

[[maybe_unused]] __device__ __constant__ double kLocalInv2PiOmega512[256] = {
    1.59154943091895346e-01, 1.53530665219902496e-01, 1.48105140217075160e-01, 1.42871344478979007e-01,
    1.37822502603982849e-01, 1.32952078622173564e-01, 1.28253767534227098e-01, 1.23721487149281856e-01,
    1.19349370211248862e-01, 1.15131756803364751e-01, 1.11063187021156071e-01, 1.07138393904328888e-01,
    1.03352296618434064e-01, 9.96999938774813660e-02, 9.61767575989878193e-02, 9.27780267832463285e-02,
    8.94994016088910133e-02, 8.63366377371158067e-02, 8.32856408171725043e-02, 8.03424611860359128e-02,
    7.75032887553740585e-02, 7.47644480792045707e-02, 7.21223935958522216e-02, 6.95737050380479116e-02,
    6.71150830052272551e-02, 6.47433446922971306e-02, 6.24554197693404853e-02, 6.02483464069259247e-02,
    5.81192674418762462e-02, 5.60654266785325581e-02, 5.40841653207257828e-02, 5.21729185298364373e-02,
    5.03292121044870353e-02, 4.85506592775688042e-02, 4.68349576264562098e-02, 4.51798860924096171e-02,
    4.35833021053073297e-02, 4.20431388099849479e-02, 4.05574023905914890e-02, 3.91241694894983241e-02,
    3.77415847174197711e-02, 3.64078582515219157e-02, 3.51212635184104532e-02, 3.38801349589979289e-02,
    3.26828658723569976e-02, 3.15279063357683520e-02, 3.04137611982708556e-02, 2.93389881451163424e-02,
    2.83021958306233987e-02, 2.73020420770131583e-02, 2.63372321368952299e-02, 2.54065170171546492e-02,
    2.45086918620698521e-02, 2.36425943935687291e-02, 2.28071034066034510e-02, 2.20011373176963107e-02,
    2.12236527647776604e-02, 2.04736432565032177e-02, 1.97501378693023949e-02, 1.90521999904707702e-02,
    1.83789261056796667e-02, 1.77294446293331763e-02, 1.71029147762584502e-02, 1.64985254732686638e-02,
    1.59154943091895339e-02, 1.53530665219902482e-02, 1.48105140217075146e-02, 1.42871344478978993e-02,
    1.37822502603982839e-02, 1.32952078622173581e-02, 1.28253767534227091e-02, 1.23721487149281856e-02,
    1.19349370211248862e-02, 1.15131756803364751e-02, 1.11063187021156074e-02, 1.07138393904328902e-02,
    1.03352296618434061e-02, 9.96999938774813591e-03, 9.61767575989878193e-03, 9.27780267832463076e-03,
    8.94994016088910237e-03, 8.63366377371158067e-03, 8.32856408171725113e-03, 8.03424611860359232e-03,
    7.75032887553740550e-03, 7.47644480792045672e-03, 7.21223935958522321e-03, 6.95737050380479047e-03,
    6.71150830052272534e-03, 6.47433446922971237e-03, 6.24554197693404783e-03, 6.02483464069259247e-03,
    5.81192674418762410e-03, 5.60654266785325615e-03, 5.40841653207257793e-03, 5.21729185298364356e-03,
    5.03292121044870370e-03, 4.85506592775687956e-03, 4.68349576264562133e-03, 4.51798860924096206e-03,
    4.35833021053073314e-03, 4.20431388099849496e-03, 4.05574023905914873e-03, 3.91241694894983293e-03,
    3.77415847174197719e-03, 3.64078582515219148e-03, 3.51212635184104541e-03, 3.38801349589979263e-03,
    3.26828658723569932e-03, 3.15279063357683485e-03, 3.04137611982708590e-03, 2.93389881451163424e-03,
    2.83021958306233987e-03, 2.73020420770131531e-03, 2.63372321368952281e-03, 2.54065170171546458e-03,
    2.45086918620698521e-03, 2.36425943935687300e-03, 2.28071034066034458e-03, 2.20011373176963096e-03,
    2.12236527647776622e-03, 2.04736432565032186e-03, 1.97501378693023958e-03, 1.90521999904707693e-03,
    1.83789261056796667e-03, 1.77294446293331775e-03, 1.71029147762584519e-03, 1.64985254732686638e-03,
    1.59154943091895356e-03, 1.53530665219902499e-03, 1.48105140217075150e-03, 1.42871344478979014e-03,
    1.37822502603982878e-03, 1.32952078622173573e-03, 1.28253767534227086e-03, 1.23721487149281860e-03,
    1.19349370211248849e-03, 1.15131756803364751e-03, 1.11063187021156074e-03, 1.07138393904328902e-03,
    1.03352296618434048e-03, 9.96999938774813460e-04, 9.61767575989878063e-04, 9.27780267832463285e-04,
    8.94994016088910237e-04, 8.63366377371158067e-04, 8.32856408171725026e-04, 8.03424611860359210e-04,
    7.75032887553740507e-04, 7.47644480792045694e-04, 7.21223935958522277e-04, 6.95737050380479047e-04,
    6.71150830052272599e-04, 6.47433446922971172e-04, 6.24554197693404870e-04, 6.02483464069259203e-04,
    5.81192674418762388e-04, 5.60654266785325506e-04, 5.40841653207257728e-04, 5.21729185298364399e-04,
    5.03292121044870326e-04, 4.85506592775688021e-04, 4.68349576264562176e-04, 4.51798860924096195e-04,
    4.35833021053073292e-04, 4.20431388099849486e-04, 4.05574023905914862e-04, 3.91241694894983241e-04,
    3.77415847174197741e-04, 3.64078582515219148e-04, 3.51212635184104530e-04, 3.38801349589979263e-04,
    3.26828658723569922e-04, 3.15279063357683485e-04, 3.04137611982708601e-04, 2.93389881451163424e-04,
    2.83021958306233954e-04, 2.73020420770131531e-04, 2.63372321368952336e-04, 2.54065170171546492e-04,
    2.45086918620698543e-04, 2.36425943935687300e-04, 2.28071034066034463e-04, 2.20011373176963118e-04,
    2.12236527647776605e-04, 2.04736432565032177e-04, 1.97501378693023952e-04, 1.90521999904707693e-04,
    1.83789261056796662e-04, 1.77294446293331786e-04, 1.71029147762584536e-04, 1.64985254732686638e-04,
    1.59154943091895351e-04, 1.53530665219902499e-04, 1.48105140217075139e-04, 1.42871344478979014e-04,
    1.37822502603982856e-04, 1.32952078622173581e-04, 1.28253767534227086e-04, 1.23721487149281860e-04,
    1.19349370211248862e-04, 1.15131756803364747e-04, 1.11063187021156066e-04, 1.07138393904328902e-04,
    1.03352296618434061e-04, 9.96999938774813591e-05, 9.61767575989878117e-05, 9.27780267832463141e-05,
    8.94994016088910182e-05, 8.63366377371158067e-05, 8.32856408171725053e-05, 8.03424611860359232e-05,
    7.75032887553740561e-05, 7.47644480792045634e-05, 7.21223935958522250e-05, 6.95737050380479047e-05,
    6.71150830052272545e-05, 6.47433446922971237e-05, 6.24554197693404870e-05, 6.02483464069259269e-05,
    5.81192674418762388e-05, 5.60654266785325615e-05, 5.40841653207257836e-05, 5.21729185298364356e-05,
    5.03292121044870354e-05, 4.85506592775687975e-05, 4.68349576264562068e-05, 4.51798860924096206e-05,
    4.35833021053073225e-05, 4.20431388099849496e-05, 4.05574023905914808e-05, 3.91241694894983301e-05,
    3.77415847174197768e-05, 3.64078582515219148e-05, 3.51212635184104530e-05, 3.38801349589979263e-05,
    3.26828658723569989e-05, 3.15279063357683494e-05, 3.04137611982708567e-05, 2.93389881451163424e-05,
    2.83021958306233961e-05, 2.73020420770131531e-05, 2.63372321368952322e-05, 2.54065170171546479e-05,
    2.45086918620698523e-05, 2.36425943935687300e-05, 2.28071034066034470e-05, 2.20011373176963096e-05,
    2.12236527647776592e-05, 2.04736432565032173e-05, 1.97501378693023959e-05, 1.90521999904707693e-05,
    1.83789261056796682e-05, 1.77294446293331775e-05, 1.71029147762584522e-05, 1.64985254732686645e-05
};

inline int classify_rope_mode(double rope_base, int dim) noexcept {
    if (dim == 256 && std::abs(rope_base - 10000.0) < 1e-6) return 1;
    if (dim == 512 && std::abs(rope_base - 1000000.0) < 1e-6) return 2;
    if (dim == 512 && std::abs(rope_base - 10000.0) < 1e-6) return 3;
    return 0;
}

__device__ __forceinline__ double rope_inv2pi_lookup(int j, int rope_mode, double neg_2_over_dim_log_base) {
    if (rope_mode == 1) return kLocalInv2PiOmega256[j];
    if (rope_mode == 2) return kGlobalInv2PiOmega512[j];
    if (rope_mode == 3) return kLocalInv2PiOmega512[j];
    return exp(double(j) * neg_2_over_dim_log_base) * kInvTwoPi;
}

struct Mask8 { uint16_t m[kMaxVerifyBatch26B]; };

union Pack8Half {
    uint4 u;
    __half2 h[4];
    __half s[8];
};

template<KvFormat Fmt>
struct RawVec8;

template<>
struct RawVec8<KvFormat::f16> {
    Pack8Half pk;
};

template<>
struct RawVec8<KvFormat::f32> {
    float4 lo;
    float4 hi;
};

template<>
struct RawVec8<KvFormat::q8_0> {
    uint2 q;
    float scale;
};

template<>
struct RawVec8<KvFormat::q4_0> {
    uint32_t q;
    float scale;
};

template<KvFormat Fmt, int Dim, bool Aligned16>
__device__ __forceinline__ RawVec8<Fmt> load_kv_raw8(const unsigned char* __restrict__ row,
                                                     int half_offset, int lane) {
    RawVec8<Fmt> r;
    if constexpr (Fmt == KvFormat::f16) {
        const __half* hp = reinterpret_cast<const __half*>(row) + half_offset;
        if constexpr (Aligned16) {
            r.pk.u = reinterpret_cast<const uint4*>(hp)[lane];
        } else {
            const __half* p = hp + lane * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) r.pk.s[c] = p[c];
        }
    } else if constexpr (Fmt == KvFormat::f32) {
        const float* fp = reinterpret_cast<const float*>(row) + half_offset;
        if constexpr (Aligned16) {
            const float4* f4 = reinterpret_cast<const float4*>(fp);
            r.lo = f4[lane * 2];
            r.hi = f4[lane * 2 + 1];
        } else {
            const float* p = fp + lane * 8;
            r.lo = make_float4(p[0], p[1], p[2], p[3]);
            r.hi = make_float4(p[4], p[5], p[6], p[7]);
        }
    } else if constexpr (Fmt == KvFormat::q8_0) {
        const unsigned char* qp = row + half_offset;
        if constexpr (Aligned16) {
            r.q = reinterpret_cast<const uint2*>(qp)[lane];
        } else {
            const unsigned char* p = qp + lane * 8;
            r.q.x = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
            r.q.y = uint32_t(p[4]) | (uint32_t(p[5]) << 8) | (uint32_t(p[6]) << 16) | (uint32_t(p[7]) << 24);
        }
        const int blk = (half_offset >> 5) + (lane >> 2);
        r.scale = __half2float(reinterpret_cast<const __half*>(row + Dim)[blk]);
    } else { // q4_0
        const unsigned char* qp = row + (half_offset >> 1);
        if constexpr (Aligned16) {
            r.q = reinterpret_cast<const uint32_t*>(qp)[lane];
        } else {
            const unsigned char* p = qp + lane * 4;
            r.q = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
        }
        const int blk = (half_offset >> 5) + (lane >> 2);
        r.scale = __half2float(reinterpret_cast<const __half*>(row + (Dim >> 1))[blk]);
    }
    return r;
}

template<KvFormat Fmt>
__device__ __forceinline__ void unpack_kv_raw8(const RawVec8<Fmt>& r, float out[8]) {
    if constexpr (Fmt == KvFormat::f16) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float2 f = __half22float2(r.pk.h[c]);
            out[2 * c]     = f.x;
            out[2 * c + 1] = f.y;
        }
    } else if constexpr (Fmt == KvFormat::f32) {
        out[0] = r.lo.x; out[1] = r.lo.y; out[2] = r.lo.z; out[3] = r.lo.w;
        out[4] = r.hi.x; out[5] = r.hi.y; out[6] = r.hi.z; out[7] = r.hi.w;
    } else if constexpr (Fmt == KvFormat::q8_0) {
        const float s = r.scale;
        out[0] = float(static_cast<int8_t>(r.q.x & 0xFFu)) * s;
        out[1] = float(static_cast<int8_t>((r.q.x >> 8) & 0xFFu)) * s;
        out[2] = float(static_cast<int8_t>((r.q.x >> 16) & 0xFFu)) * s;
        out[3] = float(static_cast<int8_t>((r.q.x >> 24) & 0xFFu)) * s;
        out[4] = float(static_cast<int8_t>(r.q.y & 0xFFu)) * s;
        out[5] = float(static_cast<int8_t>((r.q.y >> 8) & 0xFFu)) * s;
        out[6] = float(static_cast<int8_t>((r.q.y >> 16) & 0xFFu)) * s;
        out[7] = float(static_cast<int8_t>((r.q.y >> 24) & 0xFFu)) * s;
    } else { // q4_0
        const float s = r.scale;
        const uint32_t q = r.q;
        out[0] = float(int(q & 0xFu) - 8) * s;
        out[1] = float(int((q >> 4) & 0xFu) - 8) * s;
        out[2] = float(int((q >> 8) & 0xFu) - 8) * s;
        out[3] = float(int((q >> 12) & 0xFu) - 8) * s;
        out[4] = float(int((q >> 16) & 0xFu) - 8) * s;
        out[5] = float(int((q >> 20) & 0xFu) - 8) * s;
        out[6] = float(int((q >> 24) & 0xFu) - 8) * s;
        out[7] = float(int((q >> 28) & 0xFu) - 8) * s;
    }
}

template<KvFormat Fmt>
__device__ __forceinline__ uint4 pack_raw8_to_half8(const RawVec8<Fmt>& r) {
    if constexpr (Fmt == KvFormat::f16) {
        return r.pk.u;
    } else {
        float vals[8];
        unpack_kv_raw8<Fmt>(r, vals);
        union { uint4 u; __half2 h[4]; } out;
        out.h[0] = __floats2half2_rn(vals[0], vals[1]);
        out.h[1] = __floats2half2_rn(vals[2], vals[3]);
        out.h[2] = __floats2half2_rn(vals[4], vals[5]);
        out.h[3] = __floats2half2_rn(vals[6], vals[7]);
        return out.u;
    }
}

__device__ __forceinline__ float dot_f8(const float a[8], const float b[8]) {
    float s = __builtin_fmaf(a[0], b[0], 0.0f);
    s = __builtin_fmaf(a[1], b[1], s);
    s = __builtin_fmaf(a[2], b[2], s);
    s = __builtin_fmaf(a[3], b[3], s);
    s = __builtin_fmaf(a[4], b[4], s);
    s = __builtin_fmaf(a[5], b[5], s);
    s = __builtin_fmaf(a[6], b[6], s);
    s = __builtin_fmaf(a[7], b[7], s);
    return s;
}

template<KvFormat Fmt>
__device__ __forceinline__ float dot_raw8(const float q[8], const RawVec8<Fmt>& r) {
    float v[8];
    unpack_kv_raw8<Fmt>(r, v);
    return dot_f8(q, v);
}

template<KvFormat Fmt>
__device__ __forceinline__ void fma_raw8(float w, const RawVec8<Fmt>& r, float acc[8]) {
    float v[8];
    unpack_kv_raw8<Fmt>(r, v);
    #pragma unroll
    for (int c = 0; c < 8; ++c) acc[c] = __builtin_fmaf(w, v[c], acc[c]);
}

template<int Dim>
__device__ __forceinline__ void load_kv_vec8_rt(const unsigned char* __restrict__ row,
                                                int half_offset, int lane,
                                                KvFormat fmt, bool aligned16, float out[8]) {
    switch (fmt) {
        case KvFormat::f16: {
            const auto r = aligned16 ? load_kv_raw8<KvFormat::f16, Dim, true>(row, half_offset, lane)
                                     : load_kv_raw8<KvFormat::f16, Dim, false>(row, half_offset, lane);
            unpack_kv_raw8<KvFormat::f16>(r, out);
            break;
        }
        case KvFormat::f32: {
            const auto r = aligned16 ? load_kv_raw8<KvFormat::f32, Dim, true>(row, half_offset, lane)
                                     : load_kv_raw8<KvFormat::f32, Dim, false>(row, half_offset, lane);
            unpack_kv_raw8<KvFormat::f32>(r, out);
            break;
        }
        case KvFormat::q8_0: {
            const auto r = aligned16 ? load_kv_raw8<KvFormat::q8_0, Dim, true>(row, half_offset, lane)
                                     : load_kv_raw8<KvFormat::q8_0, Dim, false>(row, half_offset, lane);
            unpack_kv_raw8<KvFormat::q8_0>(r, out);
            break;
        }
        case KvFormat::q4_0: {
            const auto r = aligned16 ? load_kv_raw8<KvFormat::q4_0, Dim, true>(row, half_offset, lane)
                                     : load_kv_raw8<KvFormat::q4_0, Dim, false>(row, half_offset, lane);
            unpack_kv_raw8<KvFormat::q4_0>(r, out);
            break;
        }
    }
}

__device__ __forceinline__ bool compute_kv_range(uint32_t pos, uint32_t kv_begin, uint32_t window,
                                                 uint32_t capacity, bool ring, bool has_page_table,
                                                 bool exclusive_kv_end,
                                                 uint32_t& out_start, uint32_t& out_end) {
    if (exclusive_kv_end) {
        if (!ring && !has_page_table && pos > capacity) return false;
        if (pos <= kv_begin) {
            out_start = pos;
            out_end = pos;
            return true;
        }
        uint32_t s = kv_begin;
        if (window > 0 && pos + 1u > window) {
            const uint32_t ws = pos + 1u - window;
            if (ws > s) s = ws;
        }
        out_start = s;
        out_end = pos;
        return true;
    } else {
        if (pos < kv_begin) return false;
        if (!ring && !has_page_table && pos >= capacity) return false;
        uint32_t s = kv_begin;
        if (window > 0 && pos + 1u > window) {
            const uint32_t ws = pos + 1u - window;
            if (ws > s) s = ws;
        }
        out_start = s;
        out_end = pos + 1u;
        return true;
    }
}

} // namespace g4::gpu::m26b::attn_common

#include "arch/gfx11/attn_26b_gfx11.hpp"
#include "arch/gfx12/attn_26b_gfx12.hpp"

namespace g4::gpu::m26b {
namespace {

using namespace attn_common;

void check_hip(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("gemma4_26b_verify_attn HIP: ") + hipGetErrorString(e));
    }
}

void require(bool ok, const char* msg) {
    if (!ok) throw std::invalid_argument(std::string("gemma4_26b_verify_attn: ") + msg);
}

inline Mask8 pack_masks(const uint16_t src[kMaxVerifyBatch26B]) {
    Mask8 out{};
    for (int i = 0; i < kMaxVerifyBatch26B; ++i) out.m[i] = src[i];
    return out;
}

inline bool has_any_host_tree_mask(const Attn26BParams& p) {
    for (int i = 0; i < p.batch && i < kMaxVerifyBatch26B; ++i) {
        if (p.tree_mask[i] != 0u) return true;
    }
    return false;
}

__device__ __forceinline__ float4 load_f4_safe(const float* p) {
    return make_float4(p[0], p[1], p[2], p[3]);
}

__device__ __forceinline__ void store_f4_safe(float* p, float4 v) {
    p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w;
}

// ============================================================================
// 1. Zero-libm-power Fused QKV RMSNorm + RoPE + Dual-KV Store Helpers & Kernels
// ============================================================================

__device__ __forceinline__ void store_kv_d256_wave(const float x0[4], const float x1[4],
                                                   unsigned char* __restrict__ dst,
                                                   int lane, KvFormat fmt, bool aligned16) {
    if (fmt == KvFormat::f16) {
        union { uint2 u; __half2 h[2]; } p0, p1;
        p0.h[0] = __floats2half2_rn(x0[0], x0[1]);
        p0.h[1] = __floats2half2_rn(x0[2], x0[3]);
        p1.h[0] = __floats2half2_rn(x1[0], x1[1]);
        p1.h[1] = __floats2half2_rn(x1[2], x1[3]);
        if (aligned16) {
            reinterpret_cast<uint2*>(dst)[lane] = p0.u;
            reinterpret_cast<uint2*>(dst + 256)[lane] = p1.u;
        } else {
            __builtin_memcpy(dst + lane * 8, &p0.u, 8);
            __builtin_memcpy(dst + 256 + lane * 8, &p1.u, 8);
        }
    } else if (fmt == KvFormat::f32) {
        const float4 f0 = make_float4(x0[0], x0[1], x0[2], x0[3]);
        const float4 f1 = make_float4(x1[0], x1[1], x1[2], x1[3]);
        if (aligned16) {
            reinterpret_cast<float4*>(dst)[lane] = f0;
            reinterpret_cast<float4*>(dst + 512)[lane] = f1;
        } else {
            __builtin_memcpy(dst + lane * 16, &f0, 16);
            __builtin_memcpy(dst + 512 + lane * 16, &f1, 16);
        }
    } else if (fmt == KvFormat::q8_0) {
        const int blk0 = lane >> 3;
        const int sub = lane & 7;
        const float am0 = subwave_max_8(fmaxf(fmaxf(fabsf(x0[0]), fabsf(x0[1])), fmaxf(fabsf(x0[2]), fabsf(x0[3]))));
        const __half hs0 = __float2half_rn(am0 > 0.0f ? am0 * (1.0f / 127.0f) : 0.0f);
        const float rs0 = __half2float(hs0);
        const float inv0 = (rs0 > 0.0f) ? (1.0f / rs0) : 0.0f;
        uint32_t q0 = (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(x0[0] * inv0)))))))
                    | (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(x0[1] * inv0)))))) << 8)
                    | (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(x0[2] * inv0)))))) << 16)
                    | (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(x0[3] * inv0)))))) << 24);
        __builtin_memcpy(dst + lane * 4, &q0, 4);
        if (sub == 0) __builtin_memcpy(dst + 256 + blk0 * 2, &hs0, 2);

        const float am1 = subwave_max_8(fmaxf(fmaxf(fabsf(x1[0]), fabsf(x1[1])), fmaxf(fabsf(x1[2]), fabsf(x1[3]))));
        const __half hs1 = __float2half_rn(am1 > 0.0f ? am1 * (1.0f / 127.0f) : 0.0f);
        const float rs1 = __half2float(hs1);
        const float inv1 = (rs1 > 0.0f) ? (1.0f / rs1) : 0.0f;
        uint32_t q1 = (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(x1[0] * inv1)))))))
                    | (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(x1[1] * inv1)))))) << 8)
                    | (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(x1[2] * inv1)))))) << 16)
                    | (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(x1[3] * inv1)))))) << 24);
        __builtin_memcpy(dst + 128 + lane * 4, &q1, 4);
        if (sub == 0) __builtin_memcpy(dst + 256 + (blk0 + 4) * 2, &hs1, 2);
    } else { // q4_0
        const int blk0 = lane >> 3;
        const int sub = lane & 7;
        const float am0 = subwave_max_8(fmaxf(fmaxf(fabsf(x0[0]), fabsf(x0[1])), fmaxf(fabsf(x0[2]), fabsf(x0[3]))));
        const __half hs0 = __float2half_rn(am0 > 0.0f ? am0 * (1.0f / 7.0f) : 0.0f);
        const float rs0 = __half2float(hs0);
        const float inv0 = (rs0 > 0.0f) ? (1.0f / rs0) : 0.0f;
        const uint32_t n0 = uint32_t(max(-7, min(7, __float2int_rn(x0[0] * inv0))) + 8);
        const uint32_t n1 = uint32_t(max(-7, min(7, __float2int_rn(x0[1] * inv0))) + 8);
        const uint32_t n2 = uint32_t(max(-7, min(7, __float2int_rn(x0[2] * inv0))) + 8);
        const uint32_t n3 = uint32_t(max(-7, min(7, __float2int_rn(x0[3] * inv0))) + 8);
        const uint16_t p0 = static_cast<uint16_t>((n0 | (n1 << 4)) | ((n2 | (n3 << 4)) << 8));
        __builtin_memcpy(dst + lane * 2, &p0, 2);
        if (sub == 0) __builtin_memcpy(dst + 128 + blk0 * 2, &hs0, 2);

        const float am1 = subwave_max_8(fmaxf(fmaxf(fabsf(x1[0]), fabsf(x1[1])), fmaxf(fabsf(x1[2]), fabsf(x1[3]))));
        const __half hs1 = __float2half_rn(am1 > 0.0f ? am1 * (1.0f / 7.0f) : 0.0f);
        const float rs1 = __half2float(hs1);
        const float inv1 = (rs1 > 0.0f) ? (1.0f / rs1) : 0.0f;
        const uint32_t m0 = uint32_t(max(-7, min(7, __float2int_rn(x1[0] * inv1))) + 8);
        const uint32_t m1 = uint32_t(max(-7, min(7, __float2int_rn(x1[1] * inv1))) + 8);
        const uint32_t m2 = uint32_t(max(-7, min(7, __float2int_rn(x1[2] * inv1))) + 8);
        const uint32_t m3 = uint32_t(max(-7, min(7, __float2int_rn(x1[3] * inv1))) + 8);
        const uint16_t p1 = static_cast<uint16_t>((m0 | (m1 << 4)) | ((m2 | (m3 << 4)) << 8));
        __builtin_memcpy(dst + 64 + lane * 2, &p1, 2);
        if (sub == 0) __builtin_memcpy(dst + 128 + (blk0 + 4) * 2, &hs1, 2);
    }
}

__device__ __forceinline__ void store_kv_d512_wave(const float x0[8], const float x1[8],
                                                   unsigned char* __restrict__ dst,
                                                   int lane, KvFormat fmt, bool aligned16) {
    if (fmt == KvFormat::f16) {
        union { uint4 u; __half2 h[4]; } p0, p1;
        p0.h[0] = __floats2half2_rn(x0[0], x0[1]);
        p0.h[1] = __floats2half2_rn(x0[2], x0[3]);
        p0.h[2] = __floats2half2_rn(x0[4], x0[5]);
        p0.h[3] = __floats2half2_rn(x0[6], x0[7]);
        p1.h[0] = __floats2half2_rn(x1[0], x1[1]);
        p1.h[1] = __floats2half2_rn(x1[2], x1[3]);
        p1.h[2] = __floats2half2_rn(x1[4], x1[5]);
        p1.h[3] = __floats2half2_rn(x1[6], x1[7]);
        if (aligned16) {
            reinterpret_cast<uint4*>(dst)[lane] = p0.u;
            reinterpret_cast<uint4*>(dst + 512)[lane] = p1.u;
        } else {
            __builtin_memcpy(dst + lane * 16, &p0.u, 16);
            __builtin_memcpy(dst + 512 + lane * 16, &p1.u, 16);
        }
    } else if (fmt == KvFormat::f32) {
        const float4 f0a = make_float4(x0[0], x0[1], x0[2], x0[3]);
        const float4 f0b = make_float4(x0[4], x0[5], x0[6], x0[7]);
        const float4 f1a = make_float4(x1[0], x1[1], x1[2], x1[3]);
        const float4 f1b = make_float4(x1[4], x1[5], x1[6], x1[7]);
        if (aligned16) {
            reinterpret_cast<float4*>(dst)[lane * 2] = f0a;
            reinterpret_cast<float4*>(dst)[lane * 2 + 1] = f0b;
            reinterpret_cast<float4*>(dst + 1024)[lane * 2] = f1a;
            reinterpret_cast<float4*>(dst + 1024)[lane * 2 + 1] = f1b;
        } else {
            __builtin_memcpy(dst + lane * 32, &f0a, 16);
            __builtin_memcpy(dst + lane * 32 + 16, &f0b, 16);
            __builtin_memcpy(dst + 1024 + lane * 32, &f1a, 16);
            __builtin_memcpy(dst + 1024 + lane * 32 + 16, &f1b, 16);
        }
    } else if (fmt == KvFormat::q8_0) {
        const int blk0 = lane >> 2;
        const int sub = lane & 3;
        auto store_half_q8 = [&](const float v[8], unsigned char* qdst, unsigned char* sdst) {
            float am = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) am = fmaxf(am, fabsf(v[c]));
            am = subwave_max_4(am);
            const __half hs = __float2half_rn(am > 0.0f ? am * (1.0f / 127.0f) : 0.0f);
            const float rs = __half2float(hs);
            const float inv = (rs > 0.0f) ? (1.0f / rs) : 0.0f;
            uint2 pk;
            pk.x = (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(v[0] * inv)))))))
                 | (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(v[1] * inv)))))) << 8)
                 | (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(v[2] * inv)))))) << 16)
                 | (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(v[3] * inv)))))) << 24);
            pk.y = (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(v[4] * inv)))))))
                 | (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(v[5] * inv)))))) << 8)
                 | (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(v[6] * inv)))))) << 16)
                 | (uint32_t(uint8_t(int8_t(max(-127, min(127, __float2int_rn(v[7] * inv)))))) << 24);
            __builtin_memcpy(qdst + lane * 8, &pk, 8);
            if (sub == 0) __builtin_memcpy(sdst, &hs, 2);
        };
        store_half_q8(x0, dst, dst + 512 + blk0 * 2);
        store_half_q8(x1, dst + 256, dst + 512 + (blk0 + 8) * 2);
    } else { // q4_0
        const int blk0 = lane >> 2;
        const int sub = lane & 3;
        auto store_half_q4 = [&](const float v[8], unsigned char* qdst, unsigned char* sdst) {
            float am = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) am = fmaxf(am, fabsf(v[c]));
            am = subwave_max_4(am);
            const __half hs = __float2half_rn(am > 0.0f ? am * (1.0f / 7.0f) : 0.0f);
            const float rs = __half2float(hs);
            const float inv = (rs > 0.0f) ? (1.0f / rs) : 0.0f;
            uint32_t pk = 0u;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint32_t q = uint32_t(max(-7, min(7, __float2int_rn(v[c] * inv))) + 8);
                pk |= (q << (c * 4));
            }
            __builtin_memcpy(qdst + lane * 4, &pk, 4);
            if (sub == 0) __builtin_memcpy(sdst, &hs, 2);
        };
        store_half_q4(x0, dst, dst + 256 + blk0 * 2);
        store_half_q4(x1, dst + 128, dst + 256 + (blk0 + 8) * 2);
    }
}

__device__ __forceinline__ void apply_rope_d256_wave(float x0[4], float x1[4],
                                                     const float* __restrict__ rope_freqs,
                                                     int lane, uint32_t pos,
                                                     int rope_mode, double neg_2_over_dim_log_base) {
    const int d0 = lane * 4;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int j = d0 + c;
        bool do_rot = true;
        double inv2pi = rope_inv2pi_lookup(j, rope_mode, neg_2_over_dim_log_base);
        if (rope_freqs) {
            const float f = rope_freqs[j];
            if (f >= 1e20f) do_rot = false;
            else if (f != 1.0f) inv2pi /= double(f);
        }
        if (do_rot) {
            float sn, cs;
            rope_sincos_fast_exact(pos, inv2pi, sn, cs);
            const float a = x0[c];
            const float b = x1[c];
            x0[c] = __builtin_fmaf(a, cs, -b * sn);
            x1[c] = __builtin_fmaf(a, sn,  b * cs);
        }
    }
}

__device__ __forceinline__ void apply_rope_d512_wave(float x0[8], float x1[8],
                                                     const float* __restrict__ rope_freqs,
                                                     int lane, uint32_t pos,
                                                     int rope_mode, double neg_2_over_dim_log_base) {
    const int d0 = lane * 8;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int j = d0 + c;
        bool do_rot = true;
        double factor = 1.0;
        if (rope_freqs) {
            const float f = rope_freqs[j];
            if (f >= 1e20f) do_rot = false;
            else factor = double(f);
        }
        if (do_rot) {
            double inv2pi = rope_inv2pi_lookup(j, rope_mode, neg_2_over_dim_log_base);
            if (factor != 1.0) inv2pi /= factor;
            float sn, cs;
            rope_sincos_fast_exact(pos, inv2pi, sn, cs);
            const float a = x0[c];
            const float b = x1[c];
            x0[c] = __builtin_fmaf(a, cs, -b * sn);
            x1[c] = __builtin_fmaf(a, sn,  b * cs);
        }
    }
}

__device__ __forceinline__ void unit_rms_d256_wave(const float* __restrict__ src, int lane, float eps,
                                                   float s0[4], float s1[4]) {
    const int d0 = lane * 4;
    const float4 v0 = load_f4_safe(src + d0);
    const float4 v1 = load_f4_safe(src + 128 + d0);
    float sum_sq = __builtin_fmaf(v0.x, v0.x, 0.0f);
    sum_sq = __builtin_fmaf(v0.y, v0.y, sum_sq);
    sum_sq = __builtin_fmaf(v0.z, v0.z, sum_sq);
    sum_sq = __builtin_fmaf(v0.w, v0.w, sum_sq);
    sum_sq = __builtin_fmaf(v1.x, v1.x, sum_sq);
    sum_sq = __builtin_fmaf(v1.y, v1.y, sum_sq);
    sum_sq = __builtin_fmaf(v1.z, v1.z, sum_sq);
    sum_sq = __builtin_fmaf(v1.w, v1.w, sum_sq);
    const float inv = rsqrtf(wave_sum_32(sum_sq) * (1.0f / 256.0f) + eps);
    s0[0] = v0.x * inv; s0[1] = v0.y * inv; s0[2] = v0.z * inv; s0[3] = v0.w * inv;
    s1[0] = v1.x * inv; s1[1] = v1.y * inv; s1[2] = v1.z * inv; s1[3] = v1.w * inv;
}

__device__ __forceinline__ void unit_rms_d512_wave(const float* __restrict__ src, int lane, float eps,
                                                   float s0[8], float s1[8]) {
    const int d0 = lane * 8;
    const float4 v0a = load_f4_safe(src + d0);
    const float4 v0b = load_f4_safe(src + d0 + 4);
    const float4 v1a = load_f4_safe(src + 256 + d0);
    const float4 v1b = load_f4_safe(src + 256 + d0 + 4);
    float acc0 = __builtin_fmaf(v0a.x, v0a.x, 0.0f);
    float acc1 = __builtin_fmaf(v0a.y, v0a.y, 0.0f);
    acc0 = __builtin_fmaf(v0a.z, v0a.z, acc0); acc1 = __builtin_fmaf(v0a.w, v0a.w, acc1);
    acc0 = __builtin_fmaf(v0b.x, v0b.x, acc0); acc1 = __builtin_fmaf(v0b.y, v0b.y, acc1);
    acc0 = __builtin_fmaf(v0b.z, v0b.z, acc0); acc1 = __builtin_fmaf(v0b.w, v0b.w, acc1);
    acc0 = __builtin_fmaf(v1a.x, v1a.x, acc0); acc1 = __builtin_fmaf(v1a.y, v1a.y, acc1);
    acc0 = __builtin_fmaf(v1a.z, v1a.z, acc0); acc1 = __builtin_fmaf(v1a.w, v1a.w, acc1);
    acc0 = __builtin_fmaf(v1b.x, v1b.x, acc0); acc1 = __builtin_fmaf(v1b.y, v1b.y, acc1);
    acc0 = __builtin_fmaf(v1b.z, v1b.z, acc0); acc1 = __builtin_fmaf(v1b.w, v1b.w, acc1);
    const float inv = rsqrtf(wave_sum_32(acc0 + acc1) * (1.0f / 512.0f) + eps);
    s0[0] = v0a.x * inv; s0[1] = v0a.y * inv; s0[2] = v0a.z * inv; s0[3] = v0a.w * inv;
    s0[4] = v0b.x * inv; s0[5] = v0b.y * inv; s0[6] = v0b.z * inv; s0[7] = v0b.w * inv;
    s1[0] = v1a.x * inv; s1[1] = v1a.y * inv; s1[2] = v1a.z * inv; s1[3] = v1a.w * inv;
    s1[4] = v1b.x * inv; s1[5] = v1b.y * inv; s1[6] = v1b.z * inv; s1[7] = v1b.w * inv;
}

__device__ __forceinline__ void apply_weight_d256_wave(float x0[4], float x1[4],
                                                       const float* __restrict__ w, int lane) {
    if (!w) return;
    const int d0 = lane * 4;
    const float4 w0 = load_f4_safe(w + d0);
    const float4 w1 = load_f4_safe(w + 128 + d0);
    x0[0] *= w0.x; x0[1] *= w0.y; x0[2] *= w0.z; x0[3] *= w0.w;
    x1[0] *= w1.x; x1[1] *= w1.y; x1[2] *= w1.z; x1[3] *= w1.w;
}

__device__ __forceinline__ void apply_weight_d512_wave(float x0[8], float x1[8],
                                                       const float* __restrict__ w, int lane) {
    if (!w) return;
    const int d0 = lane * 8;
    const float4 w0a = load_f4_safe(w + d0);
    const float4 w0b = load_f4_safe(w + d0 + 4);
    const float4 w1a = load_f4_safe(w + 256 + d0);
    const float4 w1b = load_f4_safe(w + 256 + d0 + 4);
    x0[0] *= w0a.x; x0[1] *= w0a.y; x0[2] *= w0a.z; x0[3] *= w0a.w;
    x0[4] *= w0b.x; x0[5] *= w0b.y; x0[6] *= w0b.z; x0[7] *= w0b.w;
    x1[0] *= w1a.x; x1[1] *= w1a.y; x1[2] *= w1a.z; x1[3] *= w1a.w;
    x1[4] *= w1b.x; x1[5] *= w1b.y; x1[6] *= w1b.z; x1[7] *= w1b.w;
}

__global__ __launch_bounds__(128)
void qkv_norm_rope_kvstore_verify_26b_kernel(float* __restrict__ q,
                                             const float* __restrict__ k,
                                             const float* __restrict__ v,
                                             const float* __restrict__ w_q_norm,
                                             const float* __restrict__ w_k_norm,
                                             const float* __restrict__ rope_freqs,
                                             unsigned char* __restrict__ cache_k,
                                             unsigned char* __restrict__ cache_v,
                                             KvFormat k_fmt, KvFormat v_fmt,
                                             const uint32_t* __restrict__ d_positions,
                                             const uint32_t* __restrict__ d_kv_slot_base,
                                             int qh, int kvh, int dim, uint32_t capacity,
                                             bool ring, bool copy_v_from_k, float eps,
                                             int rope_mode, double neg_2_over_dim_log_base,
                                             bool aligned16_k, bool aligned16_v,
                                             const int32_t* __restrict__ page_table,
                                             uint32_t page_table_stride, uint32_t session) {
    const int row = blockIdx.x;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int hidx = int(blockIdx.y) * 4 + wave;
    const int total_h = qh + (copy_v_from_k ? kvh : (2 * kvh));
    if (hidx >= total_h) return;

    const uint32_t pos = d_positions[row];
    const uint32_t kv_pos = d_kv_slot_base ? (d_kv_slot_base[0] + uint32_t(row)) : pos;

    auto resolve_slot = [&](uint32_t& out_slot) -> bool {
        if (page_table) {
            const int32_t phys_page = page_table[size_t(session) * page_table_stride + (kv_pos >> kKvPageShift)];
            out_slot = (uint32_t(phys_page) << kKvPageShift) | (kv_pos & kKvPageMask);
            return true;
        }
        if (ring) {
            out_slot = kv_pos % capacity;
            return true;
        }
        if (kv_pos >= capacity) return false;
        out_slot = kv_pos;
        return true;
    };

    if (dim == 256) {
        if (hidx < qh) {
            if (!q) return;
            float* qp = q + (size_t(row) * qh + hidx) * 256;
            float x0[4], x1[4];
            unit_rms_d256_wave(qp, lane, eps, x0, x1);
            apply_weight_d256_wave(x0, x1, w_q_norm, lane);
            apply_rope_d256_wave(x0, x1, rope_freqs, lane, pos, rope_mode, neg_2_over_dim_log_base);
            store_f4_safe(qp + lane * 4, make_float4(x0[0], x0[1], x0[2], x0[3]));
            store_f4_safe(qp + 128 + lane * 4, make_float4(x1[0], x1[1], x1[2], x1[3]));
        } else if (hidx < qh + kvh) {
            uint32_t slot = 0u;
            if (!resolve_slot(slot)) return;
            const int kh = hidx - qh;
            const float* kp = k + (size_t(row) * kvh + kh) * 256;
            float x0[4], x1[4];
            unit_rms_d256_wave(kp, lane, eps, x0, x1);
            if (copy_v_from_k) {
                const size_t v_rb = kv_head_row_bytes(v_fmt, 256u);
                unsigned char* dst_v = cache_v + (size_t(slot) * kvh + kh) * v_rb;
                store_kv_d256_wave(x0, x1, dst_v, lane, v_fmt, aligned16_v);
            }
            apply_weight_d256_wave(x0, x1, w_k_norm, lane);
            apply_rope_d256_wave(x0, x1, rope_freqs, lane, pos, rope_mode, neg_2_over_dim_log_base);
            const size_t k_rb = kv_head_row_bytes(k_fmt, 256u);
            unsigned char* dst_k = cache_k + (size_t(slot) * kvh + kh) * k_rb;
            store_kv_d256_wave(x0, x1, dst_k, lane, k_fmt, aligned16_k);
        } else {
            uint32_t slot = 0u;
            if (!resolve_slot(slot)) return;
            const int kh = hidx - (qh + kvh);
            const float* vp = v + (size_t(row) * kvh + kh) * 256;
            float x0[4], x1[4];
            unit_rms_d256_wave(vp, lane, eps, x0, x1);
            const size_t v_rb = kv_head_row_bytes(v_fmt, 256u);
            unsigned char* dst_v = cache_v + (size_t(slot) * kvh + kh) * v_rb;
            store_kv_d256_wave(x0, x1, dst_v, lane, v_fmt, aligned16_v);
        }
    } else { // dim == 512
        if (hidx < qh) {
            if (!q) return;
            float* qp = q + (size_t(row) * qh + hidx) * 512;
            float x0[8], x1[8];
            unit_rms_d512_wave(qp, lane, eps, x0, x1);
            apply_weight_d512_wave(x0, x1, w_q_norm, lane);
            apply_rope_d512_wave(x0, x1, rope_freqs, lane, pos, rope_mode, neg_2_over_dim_log_base);
            store_f4_safe(qp + lane * 8, make_float4(x0[0], x0[1], x0[2], x0[3]));
            store_f4_safe(qp + lane * 8 + 4, make_float4(x0[4], x0[5], x0[6], x0[7]));
            store_f4_safe(qp + 256 + lane * 8, make_float4(x1[0], x1[1], x1[2], x1[3]));
            store_f4_safe(qp + 256 + lane * 8 + 4, make_float4(x1[4], x1[5], x1[6], x1[7]));
        } else if (hidx < qh + kvh) {
            uint32_t slot = 0u;
            if (!resolve_slot(slot)) return;
            const int kh = hidx - qh;
            const float* kp = k + (size_t(row) * kvh + kh) * 512;
            float x0[8], x1[8];
            unit_rms_d512_wave(kp, lane, eps, x0, x1);
            if (copy_v_from_k) {
                const size_t v_rb = kv_head_row_bytes(v_fmt, 512u);
                unsigned char* dst_v = cache_v + (size_t(slot) * kvh + kh) * v_rb;
                store_kv_d512_wave(x0, x1, dst_v, lane, v_fmt, aligned16_v);
            }
            apply_weight_d512_wave(x0, x1, w_k_norm, lane);
            apply_rope_d512_wave(x0, x1, rope_freqs, lane, pos, rope_mode, neg_2_over_dim_log_base);
            const size_t k_rb = kv_head_row_bytes(k_fmt, 512u);
            unsigned char* dst_k = cache_k + (size_t(slot) * kvh + kh) * k_rb;
            store_kv_d512_wave(x0, x1, dst_k, lane, k_fmt, aligned16_k);
        } else {
            uint32_t slot = 0u;
            if (!resolve_slot(slot)) return;
            const int kh = hidx - (qh + kvh);
            const float* vp = v + (size_t(row) * kvh + kh) * 512;
            float x0[8], x1[8];
            unit_rms_d512_wave(vp, lane, eps, x0, x1);
            const size_t v_rb = kv_head_row_bytes(v_fmt, 512u);
            unsigned char* dst_v = cache_v + (size_t(slot) * kvh + kh) * v_rb;
            store_kv_d512_wave(x0, x1, dst_v, lane, v_fmt, aligned16_v);
        }
    }
}

__global__ __launch_bounds__(128)
void q_norm_rope_mtp_26b_kernel(float* __restrict__ q,
                                const float* __restrict__ w_q_norm,
                                const float* __restrict__ rope_freqs,
                                const uint32_t* __restrict__ d_pos0,
                                int qh, int dim, float eps,
                                int rope_mode, double neg_2_over_dim_log_base) {
    const int row = blockIdx.x;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = int(blockIdx.y) * 4 + wave;
    if (h >= qh) return;

    const uint32_t pos = d_pos0[0];
    float* qp = q + (size_t(row) * qh + h) * dim;
    if (dim == 256) {
        float x0[4], x1[4];
        unit_rms_d256_wave(qp, lane, eps, x0, x1);
        apply_weight_d256_wave(x0, x1, w_q_norm, lane);
        apply_rope_d256_wave(x0, x1, rope_freqs, lane, pos, rope_mode, neg_2_over_dim_log_base);
        store_f4_safe(qp + lane * 4, make_float4(x0[0], x0[1], x0[2], x0[3]));
        store_f4_safe(qp + 128 + lane * 4, make_float4(x1[0], x1[1], x1[2], x1[3]));
    } else {
        float x0[8], x1[8];
        unit_rms_d512_wave(qp, lane, eps, x0, x1);
        apply_weight_d512_wave(x0, x1, w_q_norm, lane);
        apply_rope_d512_wave(x0, x1, rope_freqs, lane, pos, rope_mode, neg_2_over_dim_log_base);
        store_f4_safe(qp + lane * 8, make_float4(x0[0], x0[1], x0[2], x0[3]));
        store_f4_safe(qp + lane * 8 + 4, make_float4(x0[4], x0[5], x0[6], x0[7]));
        store_f4_safe(qp + 256 + lane * 8, make_float4(x1[0], x1[1], x1[2], x1[3]));
        store_f4_safe(qp + 256 + lane * 8 + 4, make_float4(x1[4], x1[5], x1[6], x1[7]));
    }
}

// ============================================================================
// 2. FP32 Wave-Cooperative Attention Kernels (B=1, F32, Mixed Format, or G>2 Fallback)
// ============================================================================

__device__ __forceinline__ void write_out_256(float* __restrict__ out_or_partials,
                                              int b, int qh, int q_head, int splits, int sp,
                                              int lane, bool valid, float m, float l,
                                              const float acc[8]) {
    if (splits == 1) {
        float* dst = out_or_partials + (size_t(b) * qh + q_head) * 256 + lane * 8;
        if (!valid) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) dst[c] = NAN;
        } else {
            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) dst[c] = acc[c] * inv_l;
        }
    } else {
        float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * 258;
        if (lane == 0) {
            part[0] = valid ? ((l > 0.0f) ? m : -INFINITY) : NAN;
            part[1] = valid ? l : 0.0f;
        }
        float* dst = part + 2 + lane * 8;
        #pragma unroll
        for (int c = 0; c < 8; ++c) dst[c] = valid ? acc[c] : NAN;
    }
}

__device__ __forceinline__ void write_out_512(float* __restrict__ out_or_partials,
                                              int b, int qh, int q_head, int splits, int sp,
                                              int lane, bool valid, float m, float l,
                                              const float acc[16]) {
    if (splits == 1) {
        float* dst = out_or_partials + (size_t(b) * qh + q_head) * 512;
        if (!valid) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                dst[lane * 8 + c] = NAN;
                dst[256 + lane * 8 + c] = NAN;
            }
        } else {
            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                dst[lane * 8 + c] = acc[c] * inv_l;
                dst[256 + lane * 8 + c] = acc[8 + c] * inv_l;
            }
        }
    } else {
        float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * 514;
        if (lane == 0) {
            part[0] = valid ? ((l > 0.0f) ? m : -INFINITY) : NAN;
            part[1] = valid ? l : 0.0f;
        }
        float* dst = part + 2;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            dst[lane * 8 + c] = valid ? acc[c] : NAN;
            dst[256 + lane * 8 + c] = valid ? acc[8 + c] : NAN;
        }
    }
}

// Local SWA FP32 wave-cooperative kernel (zero LDS, 0 barriers).
// When g == 2 and batch == 1 (1 wave = 32T), reads K/V once in registers for BOTH query heads!
template<KvFormat Fmt, bool UseTreeMask, bool MixedFmt>
__global__ __launch_bounds__(256)
void verify_attn_local_wave_kernel(const float* __restrict__ q,
                                   const unsigned char* __restrict__ ck,
                                   const unsigned char* __restrict__ cv,
                                   KvFormat kf_rt, KvFormat vf_rt,
                                   const uint32_t* __restrict__ d_pos,
                                   float* __restrict__ out_or_partials,
                                   int batch, int qh, int kvh, uint32_t capacity,
                                   uint32_t kv_begin, uint32_t window,
                                   bool ring, bool exclusive_kv_end,
                                   int splits, bool aligned16,
                                   Mask8 tree_mask,
                                   const uint16_t* __restrict__ d_tree_mask,
                                   const uint32_t* __restrict__ d_tree_kv_base) {
    constexpr int D = 256;
    const int sp = blockIdx.x;
    const int kh = blockIdx.y;
    const int b = blockIdx.z;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = qh / kvh;
    if (wave >= g) return;

    const int q_head = kh * g + wave;
    const uint32_t kv_base_eff = d_tree_kv_base ? d_tree_kv_base[0] : d_pos[0];
    const uint16_t mask_b = d_tree_mask ? d_tree_mask[b] : tree_mask.m[b];
    const uint32_t pos = exclusive_kv_end ? d_pos[0] : d_pos[b];

    uint32_t range_start = 0u, range_end = 0u;
    bool valid = false;
    if constexpr (UseTreeMask) {
        valid = ring || (kv_base_eff + uint32_t(batch) <= capacity);
        uint32_t ps = kv_begin;
        if (window > 0 && pos + 1u > window) {
            const uint32_t ws = pos + 1u - window;
            if (ws > ps) ps = ws;
        }
        range_start = min(ps, kv_base_eff);
        range_end = kv_base_eff + uint32_t(batch);
    } else {
        valid = compute_kv_range(pos, kv_begin, window, capacity, ring, false,
                                 exclusive_kv_end, range_start, range_end);
    }

    float m = -INFINITY;
    float l = 0.0f;
    float acc[8]{};

    if (!valid) {
        write_out_256(out_or_partials, b, qh, q_head, splits, sp, lane, false, m, l, acc);
        return;
    }

    const uint32_t total_keys = (range_end > range_start) ? (range_end - range_start) : 0u;
    const uint32_t chunk_sz = (total_keys + uint32_t(splits) - 1u) / uint32_t(splits);
    const uint32_t k0 = range_start + uint32_t(sp) * chunk_sz;
    const uint32_t k1 = (k0 < range_end) ? min(range_end, k0 + chunk_sz) : k0;

    if (k0 >= k1) {
        write_out_256(out_or_partials, b, qh, q_head, splits, sp, lane, true, m, l, acc);
        return;
    }

    const float* qp = q + (size_t(b) * qh + q_head) * D + lane * 8;
    float q_reg[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) q_reg[c] = qp[c];

    const size_t k_rb = kv_head_row_bytes(MixedFmt ? kf_rt : Fmt, D);
    const size_t v_rb = kv_head_row_bytes(MixedFmt ? vf_rt : Fmt, D);

    for (uint32_t pk = k0; pk < k1; ++pk) {
        if constexpr (UseTreeMask) {
            if (pk >= kv_base_eff) {
                const uint32_t j = pk - kv_base_eff;
                if (j >= uint32_t(batch) || (((mask_b >> j) & 1u) == 0u)) continue;
            }
        }
        const uint32_t slot = ring ? (pk % capacity) : pk;
        const size_t row_idx = size_t(slot) * kvh + kh;
        const unsigned char* k_row = ck + row_idx * k_rb;
        const unsigned char* v_row = cv + row_idx * v_rb;

        if constexpr (MixedFmt) {
            float kv[8], vv[8];
            load_kv_vec8_rt<D>(k_row, 0, lane, kf_rt, aligned16, kv);
            const float score = wave_sum_32(dot_f8(q_reg, kv));
            const float m_new = fmaxf(m, score);
            const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            const float w = expf(score - m_new);
            l = l * alpha + w;
            m = m_new;
            load_kv_vec8_rt<D>(v_row, 0, lane, vf_rt, aligned16, vv);
            #pragma unroll
            for (int c = 0; c < 8; ++c) acc[c] = __builtin_fmaf(w, vv[c], acc[c] * alpha);
        } else {
            const auto rk = aligned16 ? load_kv_raw8<Fmt, D, true>(k_row, 0, lane)
                                      : load_kv_raw8<Fmt, D, false>(k_row, 0, lane);
            const float score = wave_sum_32(dot_raw8<Fmt>(q_reg, rk));
            const auto rv = aligned16 ? load_kv_raw8<Fmt, D, true>(v_row, 0, lane)
                                      : load_kv_raw8<Fmt, D, false>(v_row, 0, lane);
            const float m_new = fmaxf(m, score);
            const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            const float w = expf(score - m_new);
            l = l * alpha + w;
            m = m_new;
            #pragma unroll
            for (int c = 0; c < 8; ++c) acc[c] *= alpha;
            fma_raw8<Fmt>(w, rv, acc);
        }
    }

    write_out_256(out_or_partials, b, qh, q_head, splits, sp, lane, true, m, l, acc);
}

// Local SWA B=1 G=2 1-wave 2-head fused kernel: loads each K/V row ONCE in VGPRs for both Q heads!
template<KvFormat Fmt, bool UseTreeMask>
__global__ __launch_bounds__(32)
void verify_attn_local_b1_g2_kernel(const float* __restrict__ q,
                                    const unsigned char* __restrict__ ck,
                                    const unsigned char* __restrict__ cv,
                                    const uint32_t* __restrict__ d_pos,
                                    float* __restrict__ out_or_partials,
                                    int qh, int kvh, uint32_t capacity,
                                    uint32_t kv_begin, uint32_t window,
                                    bool ring, bool exclusive_kv_end,
                                    int splits, bool aligned16,
                                    Mask8 tree_mask,
                                    const uint16_t* __restrict__ d_tree_mask,
                                    const uint32_t* __restrict__ d_tree_kv_base) {
    constexpr int D = 256;
    const int sp = blockIdx.x;
    const int kh = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int qh0 = kh * 2;
    const int qh1 = qh0 + 1;

    const uint32_t kv_base_eff = d_tree_kv_base ? d_tree_kv_base[0] : d_pos[0];
    const uint16_t mask0 = d_tree_mask ? d_tree_mask[0] : tree_mask.m[0];
    const uint32_t pos = d_pos[0];

    uint32_t range_start = 0u, range_end = 0u;
    bool valid = false;
    if constexpr (UseTreeMask) {
        valid = ring || (kv_base_eff + 1u <= capacity);
        uint32_t ps = kv_begin;
        if (window > 0 && pos + 1u > window) {
            const uint32_t ws = pos + 1u - window;
            if (ws > ps) ps = ws;
        }
        range_start = min(ps, kv_base_eff);
        range_end = kv_base_eff + 1u;
    } else {
        valid = compute_kv_range(pos, kv_begin, window, capacity, ring, false,
                                 exclusive_kv_end, range_start, range_end);
    }

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float acc0[8]{}, acc1[8]{};

    if (!valid) {
        write_out_256(out_or_partials, 0, qh, qh0, splits, sp, lane, false, m0, l0, acc0);
        write_out_256(out_or_partials, 0, qh, qh1, splits, sp, lane, false, m1, l1, acc1);
        return;
    }

    const uint32_t total_keys = (range_end > range_start) ? (range_end - range_start) : 0u;
    const uint32_t chunk_sz = (total_keys + uint32_t(splits) - 1u) / uint32_t(splits);
    const uint32_t k0 = range_start + uint32_t(sp) * chunk_sz;
    const uint32_t k1 = (k0 < range_end) ? min(range_end, k0 + chunk_sz) : k0;

    if (k0 >= k1) {
        write_out_256(out_or_partials, 0, qh, qh0, splits, sp, lane, true, m0, l0, acc0);
        write_out_256(out_or_partials, 0, qh, qh1, splits, sp, lane, true, m1, l1, acc1);
        return;
    }

    const float* qp0 = q + size_t(qh0) * D + lane * 8;
    const float* qp1 = q + size_t(qh1) * D + lane * 8;
    float q0[8], q1[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) { q0[c] = qp0[c]; q1[c] = qp1[c]; }

    const size_t rb = kv_head_row_bytes(Fmt, D);

    for (uint32_t pk = k0; pk < k1; ++pk) {
        if constexpr (UseTreeMask) {
            if (pk >= kv_base_eff && ((mask0 & 1u) == 0u)) continue;
        }
        const uint32_t slot = ring ? (pk % capacity) : pk;
        const size_t row_idx = size_t(slot) * kvh + kh;
        const auto rk = aligned16 ? load_kv_raw8<Fmt, D, true>(ck + row_idx * rb, 0, lane)
                                  : load_kv_raw8<Fmt, D, false>(ck + row_idx * rb, 0, lane);
        float kv[8];
        unpack_kv_raw8<Fmt>(rk, kv);
        const float sc0 = wave_sum_32(dot_f8(q0, kv));
        const float sc1 = wave_sum_32(dot_f8(q1, kv));

        const auto rv = aligned16 ? load_kv_raw8<Fmt, D, true>(cv + row_idx * rb, 0, lane)
                                  : load_kv_raw8<Fmt, D, false>(cv + row_idx * rb, 0, lane);
        float vv[8];
        unpack_kv_raw8<Fmt>(rv, vv);

        const float m0_new = fmaxf(m0, sc0);
        const float a0 = (l0 > 0.0f) ? expf(m0 - m0_new) : 0.0f;
        const float w0 = expf(sc0 - m0_new);
        l0 = l0 * a0 + w0;
        m0 = m0_new;

        const float m1_new = fmaxf(m1, sc1);
        const float a1 = (l1 > 0.0f) ? expf(m1 - m1_new) : 0.0f;
        const float w1 = expf(sc1 - m1_new);
        l1 = l1 * a1 + w1;
        m1 = m1_new;

        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            acc0[c] = __builtin_fmaf(w0, vv[c], acc0[c] * a0);
            acc1[c] = __builtin_fmaf(w1, vv[c], acc1[c] * a1);
        }
    }

    write_out_256(out_or_partials, 0, qh, qh0, splits, sp, lane, true, m0, l0, acc0);
    write_out_256(out_or_partials, 0, qh, qh1, splits, sp, lane, true, m1, l1, acc1);
}

// Global Dual-KV FP32 wave-cooperative kernel (D=512, linear + paged, 0 LDS).
template<KvFormat Fmt, bool UseTreeMask, bool MixedFmt>
__global__ __launch_bounds__(256)
void verify_attn_global_wave_kernel(const float* __restrict__ q,
                                    const unsigned char* __restrict__ ck,
                                    const unsigned char* __restrict__ cv,
                                    KvFormat kf_rt, KvFormat vf_rt,
                                    const uint32_t* __restrict__ d_pos,
                                    float* __restrict__ out_or_partials,
                                    int batch, int qh, int kvh, uint32_t capacity,
                                    uint32_t kv_begin, bool exclusive_kv_end,
                                    int splits, bool aligned16,
                                    const int32_t* __restrict__ page_table,
                                    uint32_t page_table_stride, uint32_t session,
                                    Mask8 tree_mask,
                                    const uint16_t* __restrict__ d_tree_mask,
                                    const uint32_t* __restrict__ d_tree_kv_base) {
    constexpr int D = 512;
    const int sp = blockIdx.x;
    const int kh = blockIdx.y;
    const int b = blockIdx.z;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = qh / kvh;
    if (wave >= g) return;

    const int q_head = kh * g + wave;
    const uint32_t kv_base_eff = d_tree_kv_base ? d_tree_kv_base[0] : d_pos[0];
    const uint16_t mask_b = d_tree_mask ? d_tree_mask[b] : tree_mask.m[b];
    const uint32_t pos = exclusive_kv_end ? d_pos[0] : d_pos[b];

    uint32_t range_start = 0u, range_end = 0u;
    bool valid = false;
    if constexpr (UseTreeMask) {
        valid = (page_table != nullptr) || (kv_base_eff + uint32_t(batch) <= capacity);
        range_start = min(kv_begin, kv_base_eff);
        range_end = kv_base_eff + uint32_t(batch);
    } else {
        valid = compute_kv_range(pos, kv_begin, 0u, capacity, false,
                                 page_table != nullptr, exclusive_kv_end,
                                 range_start, range_end);
    }

    float m = -INFINITY;
    float l = 0.0f;
    float acc[16]{};

    if (!valid) {
        write_out_512(out_or_partials, b, qh, q_head, splits, sp, lane, false, m, l, acc);
        return;
    }

    const uint32_t total_keys = (range_end > range_start) ? (range_end - range_start) : 0u;
    const uint32_t chunk_sz = (total_keys + uint32_t(splits) - 1u) / uint32_t(splits);
    const uint32_t k0 = range_start + uint32_t(sp) * chunk_sz;
    const uint32_t k1 = (k0 < range_end) ? min(range_end, k0 + chunk_sz) : k0;

    if (k0 >= k1) {
        write_out_512(out_or_partials, b, qh, q_head, splits, sp, lane, true, m, l, acc);
        return;
    }

    const float* qp = q + (size_t(b) * qh + q_head) * D;
    float q_reg[16];
    const int d_lo0 = lane * 8;
    const int d_hi0 = 256 + d_lo0;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        q_reg[c]     = qp[d_lo0 + c];
        q_reg[8 + c] = qp[d_hi0 + c];
    }

    const int32_t* __restrict__ pt = page_table
        ? (page_table + size_t(session) * page_table_stride)
        : nullptr;
    const size_t k_rb = kv_head_row_bytes(MixedFmt ? kf_rt : Fmt, D);
    const size_t v_rb = kv_head_row_bytes(MixedFmt ? vf_rt : Fmt, D);

    for (uint32_t pk = k0; pk < k1; ++pk) {
        if constexpr (UseTreeMask) {
            if (pk >= kv_base_eff) {
                const uint32_t j = pk - kv_base_eff;
                if (j >= uint32_t(batch) || (((mask_b >> j) & 1u) == 0u)) continue;
            }
        }
        const uint32_t slot = pt
            ? ((uint32_t(pt[pk >> kKvPageShift]) << kKvPageShift) | (pk & kKvPageMask))
            : pk;
        const size_t row_idx = size_t(slot) * kvh + kh;
        const unsigned char* k_row = ck + row_idx * k_rb;
        const unsigned char* v_row = cv + row_idx * v_rb;

        if constexpr (MixedFmt) {
            float kl[8], khv[8], vl[8], vhv[8];
            load_kv_vec8_rt<D>(k_row, 0, lane, kf_rt, aligned16, kl);
            load_kv_vec8_rt<D>(k_row, 256, lane, kf_rt, aligned16, khv);
            const float score = wave_sum_32(dot_f8(q_reg, kl) + dot_f8(q_reg + 8, khv));
            const float m_new = fmaxf(m, score);
            const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            const float w = expf(score - m_new);
            l = l * alpha + w;
            m = m_new;
            load_kv_vec8_rt<D>(v_row, 0, lane, vf_rt, aligned16, vl);
            load_kv_vec8_rt<D>(v_row, 256, lane, vf_rt, aligned16, vhv);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                acc[c]     = __builtin_fmaf(w, vl[c], acc[c] * alpha);
                acc[8 + c] = __builtin_fmaf(w, vhv[c], acc[8 + c] * alpha);
            }
        } else {
            const auto rk_lo = aligned16 ? load_kv_raw8<Fmt, D, true>(k_row, 0, lane)
                                         : load_kv_raw8<Fmt, D, false>(k_row, 0, lane);
            const auto rk_hi = aligned16 ? load_kv_raw8<Fmt, D, true>(k_row, 256, lane)
                                         : load_kv_raw8<Fmt, D, false>(k_row, 256, lane);
            const float score = wave_sum_32(dot_raw8<Fmt>(q_reg, rk_lo) + dot_raw8<Fmt>(q_reg + 8, rk_hi));
            const auto rv_lo = aligned16 ? load_kv_raw8<Fmt, D, true>(v_row, 0, lane)
                                         : load_kv_raw8<Fmt, D, false>(v_row, 0, lane);
            const auto rv_hi = aligned16 ? load_kv_raw8<Fmt, D, true>(v_row, 256, lane)
                                         : load_kv_raw8<Fmt, D, false>(v_row, 256, lane);
            const float m_new = fmaxf(m, score);
            const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            const float w = expf(score - m_new);
            l = l * alpha + w;
            m = m_new;
            #pragma unroll
            for (int c = 0; c < 16; ++c) acc[c] *= alpha;
            fma_raw8<Fmt>(w, rv_lo, acc);
            fma_raw8<Fmt>(w, rv_hi, acc + 8);
        }
    }

    write_out_512(out_or_partials, b, qh, q_head, splits, sp, lane, true, m, l, acc);
}

// 4-CTA/head wave-cooperative split merge (supports splits 1..128).
template<int Dim>
__global__ __launch_bounds__(64)
void merge_attn_splits_26b_kernel(const float* __restrict__ partials,
                                  float* __restrict__ out,
                                  int qh, int splits) {
    __shared__ float s_w[128];
    __shared__ float s_wmax[2];
    __shared__ float s_wden[2];
    __shared__ float s_wnan[2];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int chunk = blockIdx.x; // 0..3
    const int h = blockIdx.y;
    const int b = blockIdx.z;

    const size_t stride = size_t(Dim + 2);
    const float* __restrict__ base = partials + (size_t(b) * qh + h) * size_t(splits) * stride;

    const int s0 = tid;
    const int s1 = tid + 64;
    const float sm0 = (s0 < splits) ? base[size_t(s0) * stride + 0] : -INFINITY;
    const float sd0 = (s0 < splits) ? base[size_t(s0) * stride + 1] : 0.0f;
    const float sm1 = (s1 < splits) ? base[size_t(s1) * stride + 0] : -INFINITY;
    const float sd1 = (s1 < splits) ? base[size_t(s1) * stride + 1] : 0.0f;

    const float nan_flag = (((s0 < splits) && __builtin_isnan(sm0)) ||
                            ((s1 < splits) && __builtin_isnan(sm1))) ? 1.0f : 0.0f;
    const float w_nan = wave_max_32(nan_flag);
    const float m0 = (sd0 > 0.0f) ? sm0 : -INFINITY;
    const float m1 = (sd1 > 0.0f) ? sm1 : -INFINITY;
    const float w_mx = wave_max_32(fmaxf(m0, m1));
    if (lane == 0) {
        s_wmax[wave] = w_mx;
        s_wnan[wave] = w_nan;
    }
    __syncthreads();

    const bool has_nan = (s_wnan[0] > 0.0f) || (s_wnan[1] > 0.0f);
    const float cm = fmaxf(s_wmax[0], s_wmax[1]);
    const float w0 = (!has_nan && s0 < splits && sd0 > 0.0f) ? expf(sm0 - cm) : 0.0f;
    const float w1 = (!has_nan && s1 < splits && sd1 > 0.0f) ? expf(sm1 - cm) : 0.0f;
    if (s0 < splits) s_w[s0] = w0;
    if (s1 < splits) s_w[s1] = w1;
    const float w_dn = wave_sum_32(__builtin_fmaf(w0, sd0, __builtin_fmaf(w1, sd1, 0.0f)));
    if (lane == 0) s_wden[wave] = w_dn;
    __syncthreads();

    const float cd = s_wden[0] + s_wden[1];
    const float inv_l = (cd > 0.0f) ? (1.0f / cd) : 0.0f;
    float* __restrict__ dst = out + (size_t(b) * qh + h) * Dim;

    if constexpr (Dim == 512) {
        const int col2 = chunk * 128 + tid * 2;
        if (has_nan) {
            dst[col2] = NAN;
            dst[col2 + 1] = NAN;
            return;
        }
        if (cd == 0.0f) {
            dst[col2] = 0.0f;
            dst[col2 + 1] = 0.0f;
            return;
        }
        float a0 = 0.0f, a1 = 0.0f;
        int s = 0;
        for (; s + 3 < splits; s += 4) {
            const float wt0 = s_w[s], wt1 = s_w[s + 1], wt2 = s_w[s + 2], wt3 = s_w[s + 3];
            const float* __restrict__ r0 = base + size_t(s) * stride + 2 + col2;
            const float* __restrict__ r1 = r0 + stride;
            const float* __restrict__ r2 = r1 + stride;
            const float* __restrict__ r3 = r2 + stride;
            if (wt0 != 0.0f) { a0 = __builtin_fmaf(wt0, r0[0], a0); a1 = __builtin_fmaf(wt0, r0[1], a1); }
            if (wt1 != 0.0f) { a0 = __builtin_fmaf(wt1, r1[0], a0); a1 = __builtin_fmaf(wt1, r1[1], a1); }
            if (wt2 != 0.0f) { a0 = __builtin_fmaf(wt2, r2[0], a0); a1 = __builtin_fmaf(wt2, r2[1], a1); }
            if (wt3 != 0.0f) { a0 = __builtin_fmaf(wt3, r3[0], a0); a1 = __builtin_fmaf(wt3, r3[1], a1); }
        }
        for (; s < splits; ++s) {
            const float wt = s_w[s];
            if (wt != 0.0f) {
                const float* __restrict__ r = base + size_t(s) * stride + 2 + col2;
                a0 = __builtin_fmaf(wt, r[0], a0);
                a1 = __builtin_fmaf(wt, r[1], a1);
            }
        }
        dst[col2]     = a0 * inv_l;
        dst[col2 + 1] = a1 * inv_l;
    } else {
        const int col = chunk * 64 + tid;
        if (has_nan) {
            dst[col] = NAN;
            return;
        }
        if (cd == 0.0f) {
            dst[col] = 0.0f;
            return;
        }
        float a = 0.0f;
        int s = 0;
        for (; s + 3 < splits; s += 4) {
            const float wt0 = s_w[s], wt1 = s_w[s + 1], wt2 = s_w[s + 2], wt3 = s_w[s + 3];
            const float* __restrict__ r0 = base + size_t(s) * stride + 2 + col;
            if (wt0 != 0.0f) a = __builtin_fmaf(wt0, r0[0], a);
            if (wt1 != 0.0f) a = __builtin_fmaf(wt1, r0[stride], a);
            if (wt2 != 0.0f) a = __builtin_fmaf(wt2, r0[2 * stride], a);
            if (wt3 != 0.0f) a = __builtin_fmaf(wt3, r0[3 * stride], a);
        }
        for (; s < splits; ++s) {
            const float wt = s_w[s];
            if (wt != 0.0f) a = __builtin_fmaf(wt, base[size_t(s) * stride + 2 + col], a);
        }
        dst[col] = a * inv_l;
    }
}

// Dispatch helpers for arch-isolated WMMA and FP32 wave attention kernels.
template<KvFormat Fmt, bool UseTreeMask>
void launch_local_wmma_arch(g4::gpu_arch::WmmaArch arch, dim3 grid,
                            const float* q, const unsigned char* ck, const unsigned char* cv,
                            const uint32_t* d_pos, float* dst, const Attn26BParams& p,
                            int splits, Mask8 tm, hipStream_t stream) {
    if (arch == g4::gpu_arch::WmmaArch::rdna4) {
        hipLaunchKernelGGL((arch_gfx12::verify_attn_local_wmma_gfx12_kernel<Fmt, UseTreeMask>),
                           grid, dim3(128), 0, stream,
                           q, ck, cv, d_pos, dst, p.batch, p.query_heads, p.kv_heads, p.capacity,
                           p.kv_begin, p.window, p.ring, p.exclusive_kv_end, splits,
                           tm, p.d_tree_mask, p.d_tree_kv_base);
    } else {
        hipLaunchKernelGGL((arch_gfx11::verify_attn_local_wmma_gfx11_kernel<Fmt, UseTreeMask>),
                           grid, dim3(128), 0, stream,
                           q, ck, cv, d_pos, dst, p.batch, p.query_heads, p.kv_heads, p.capacity,
                           p.kv_begin, p.window, p.ring, p.exclusive_kv_end, splits,
                           tm, p.d_tree_mask, p.d_tree_kv_base);
    }
}

template<bool UseTreeMask>
void launch_local_wmma_dispatch(g4::gpu_arch::WmmaArch arch, KvFormat fmt, dim3 grid,
                                const float* q, const unsigned char* ck, const unsigned char* cv,
                                const uint32_t* d_pos, float* dst, const Attn26BParams& p,
                                int splits, Mask8 tm, hipStream_t stream) {
    switch (fmt) {
        case KvFormat::f16:  launch_local_wmma_arch<KvFormat::f16,  UseTreeMask>(arch, grid, q, ck, cv, d_pos, dst, p, splits, tm, stream); break;
        case KvFormat::q8_0: launch_local_wmma_arch<KvFormat::q8_0, UseTreeMask>(arch, grid, q, ck, cv, d_pos, dst, p, splits, tm, stream); break;
        case KvFormat::q4_0: launch_local_wmma_arch<KvFormat::q4_0, UseTreeMask>(arch, grid, q, ck, cv, d_pos, dst, p, splits, tm, stream); break;
        default: break;
    }
}

template<bool UseTreeMask>
void launch_local_wave_dispatch(KvFormat kf, KvFormat vf, bool aligned16,
                                const float* q, const unsigned char* ck, const unsigned char* cv,
                                const uint32_t* d_pos, float* dst, const Attn26BParams& p,
                                int splits, Mask8 tm, hipStream_t stream) {
    const int g = p.query_heads / p.kv_heads;
    if (p.batch == 1 && g == 2 && kf == vf) {
        const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(p.kv_heads), 1u);
        switch (kf) {
            case KvFormat::f16:
                hipLaunchKernelGGL((verify_attn_local_b1_g2_kernel<KvFormat::f16, UseTreeMask>),
                                   grid, dim3(32), 0, stream,
                                   q, ck, cv, d_pos, dst, p.query_heads, p.kv_heads, p.capacity,
                                   p.kv_begin, p.window, p.ring, p.exclusive_kv_end, splits, aligned16,
                                   tm, p.d_tree_mask, p.d_tree_kv_base);
                return;
            case KvFormat::q8_0:
                hipLaunchKernelGGL((verify_attn_local_b1_g2_kernel<KvFormat::q8_0, UseTreeMask>),
                                   grid, dim3(32), 0, stream,
                                   q, ck, cv, d_pos, dst, p.query_heads, p.kv_heads, p.capacity,
                                   p.kv_begin, p.window, p.ring, p.exclusive_kv_end, splits, aligned16,
                                   tm, p.d_tree_mask, p.d_tree_kv_base);
                return;
            case KvFormat::q4_0:
                hipLaunchKernelGGL((verify_attn_local_b1_g2_kernel<KvFormat::q4_0, UseTreeMask>),
                                   grid, dim3(32), 0, stream,
                                   q, ck, cv, d_pos, dst, p.query_heads, p.kv_heads, p.capacity,
                                   p.kv_begin, p.window, p.ring, p.exclusive_kv_end, splits, aligned16,
                                   tm, p.d_tree_mask, p.d_tree_kv_base);
                return;
            case KvFormat::f32:
                hipLaunchKernelGGL((verify_attn_local_b1_g2_kernel<KvFormat::f32, UseTreeMask>),
                                   grid, dim3(32), 0, stream,
                                   q, ck, cv, d_pos, dst, p.query_heads, p.kv_heads, p.capacity,
                                   p.kv_begin, p.window, p.ring, p.exclusive_kv_end, splits, aligned16,
                                   tm, p.d_tree_mask, p.d_tree_kv_base);
                return;
        }
    }

    const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(p.kv_heads), static_cast<unsigned>(p.batch));
    const dim3 block(static_cast<unsigned>(g * 32));
    if (kf != vf) {
        hipLaunchKernelGGL((verify_attn_local_wave_kernel<KvFormat::f16, UseTreeMask, true>),
                           grid, block, 0, stream,
                           q, ck, cv, kf, vf, d_pos, dst, p.batch, p.query_heads, p.kv_heads, p.capacity,
                           p.kv_begin, p.window, p.ring, p.exclusive_kv_end, splits, aligned16,
                           tm, p.d_tree_mask, p.d_tree_kv_base);
        return;
    }
    switch (kf) {
        case KvFormat::f16:
            hipLaunchKernelGGL((verify_attn_local_wave_kernel<KvFormat::f16, UseTreeMask, false>),
                               grid, block, 0, stream,
                               q, ck, cv, kf, vf, d_pos, dst, p.batch, p.query_heads, p.kv_heads, p.capacity,
                               p.kv_begin, p.window, p.ring, p.exclusive_kv_end, splits, aligned16,
                               tm, p.d_tree_mask, p.d_tree_kv_base);
            break;
        case KvFormat::f32:
            hipLaunchKernelGGL((verify_attn_local_wave_kernel<KvFormat::f32, UseTreeMask, false>),
                               grid, block, 0, stream,
                               q, ck, cv, kf, vf, d_pos, dst, p.batch, p.query_heads, p.kv_heads, p.capacity,
                               p.kv_begin, p.window, p.ring, p.exclusive_kv_end, splits, aligned16,
                               tm, p.d_tree_mask, p.d_tree_kv_base);
            break;
        case KvFormat::q8_0:
            hipLaunchKernelGGL((verify_attn_local_wave_kernel<KvFormat::q8_0, UseTreeMask, false>),
                               grid, block, 0, stream,
                               q, ck, cv, kf, vf, d_pos, dst, p.batch, p.query_heads, p.kv_heads, p.capacity,
                               p.kv_begin, p.window, p.ring, p.exclusive_kv_end, splits, aligned16,
                               tm, p.d_tree_mask, p.d_tree_kv_base);
            break;
        case KvFormat::q4_0:
            hipLaunchKernelGGL((verify_attn_local_wave_kernel<KvFormat::q4_0, UseTreeMask, false>),
                               grid, block, 0, stream,
                               q, ck, cv, kf, vf, d_pos, dst, p.batch, p.query_heads, p.kv_heads, p.capacity,
                               p.kv_begin, p.window, p.ring, p.exclusive_kv_end, splits, aligned16,
                               tm, p.d_tree_mask, p.d_tree_kv_base);
            break;
    }
}

template<KvFormat Fmt, bool UseTreeMask, int MaxQ>
void launch_global_wmma_arch(g4::gpu_arch::WmmaArch arch, dim3 grid,
                             const float* q, const unsigned char* ck, const unsigned char* cv,
                             const uint32_t* d_pos, float* dst, const Attn26BParams& p,
                             int splits, Mask8 tm, hipStream_t stream) {
    if (arch == g4::gpu_arch::WmmaArch::rdna4) {
        hipLaunchKernelGGL((arch_gfx12::verify_attn_global_wmma_gfx12_kernel<Fmt, UseTreeMask, MaxQ>),
                           grid, dim3(256), 0, stream,
                           q, ck, cv, d_pos, dst, p.batch, p.query_heads, p.kv_heads, p.capacity,
                           p.kv_begin, p.exclusive_kv_end, splits,
                           p.page_table, p.page_table_stride, p.session,
                           tm, p.d_tree_mask, p.d_tree_kv_base);
    } else {
        hipLaunchKernelGGL((arch_gfx11::verify_attn_global_wmma_gfx11_kernel<Fmt, UseTreeMask, MaxQ>),
                           grid, dim3(256), 0, stream,
                           q, ck, cv, d_pos, dst, p.batch, p.query_heads, p.kv_heads, p.capacity,
                           p.kv_begin, p.exclusive_kv_end, splits,
                           p.page_table, p.page_table_stride, p.session,
                           tm, p.d_tree_mask, p.d_tree_kv_base);
    }
}

template<bool UseTreeMask, int MaxQ>
void launch_global_wmma_dispatch(g4::gpu_arch::WmmaArch arch, KvFormat fmt, dim3 grid,
                                 const float* q, const unsigned char* ck, const unsigned char* cv,
                                 const uint32_t* d_pos, float* dst, const Attn26BParams& p,
                                 int splits, Mask8 tm, hipStream_t stream) {
    switch (fmt) {
        case KvFormat::f16:  launch_global_wmma_arch<KvFormat::f16,  UseTreeMask, MaxQ>(arch, grid, q, ck, cv, d_pos, dst, p, splits, tm, stream); break;
        case KvFormat::q8_0: launch_global_wmma_arch<KvFormat::q8_0, UseTreeMask, MaxQ>(arch, grid, q, ck, cv, d_pos, dst, p, splits, tm, stream); break;
        case KvFormat::q4_0: launch_global_wmma_arch<KvFormat::q4_0, UseTreeMask, MaxQ>(arch, grid, q, ck, cv, d_pos, dst, p, splits, tm, stream); break;
        default: break;
    }
}

template<bool UseTreeMask>
void launch_global_wave_dispatch(KvFormat kf, KvFormat vf, bool aligned16,
                                 const float* q, const unsigned char* ck, const unsigned char* cv,
                                 const uint32_t* d_pos, float* dst, const Attn26BParams& p,
                                 int splits, Mask8 tm, hipStream_t stream) {
    const int g = p.query_heads / p.kv_heads;
    const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(p.kv_heads), static_cast<unsigned>(p.batch));
    const dim3 block(static_cast<unsigned>(g * 32));
    if (kf != vf) {
        hipLaunchKernelGGL((verify_attn_global_wave_kernel<KvFormat::f16, UseTreeMask, true>),
                           grid, block, 0, stream,
                           q, ck, cv, kf, vf, d_pos, dst, p.batch, p.query_heads, p.kv_heads, p.capacity,
                           p.kv_begin, p.exclusive_kv_end, splits, aligned16,
                           p.page_table, p.page_table_stride, p.session,
                           tm, p.d_tree_mask, p.d_tree_kv_base);
        return;
    }
    switch (kf) {
        case KvFormat::f16:
            hipLaunchKernelGGL((verify_attn_global_wave_kernel<KvFormat::f16, UseTreeMask, false>),
                               grid, block, 0, stream,
                               q, ck, cv, kf, vf, d_pos, dst, p.batch, p.query_heads, p.kv_heads, p.capacity,
                               p.kv_begin, p.exclusive_kv_end, splits, aligned16,
                               p.page_table, p.page_table_stride, p.session,
                               tm, p.d_tree_mask, p.d_tree_kv_base);
            break;
        case KvFormat::f32:
            hipLaunchKernelGGL((verify_attn_global_wave_kernel<KvFormat::f32, UseTreeMask, false>),
                               grid, block, 0, stream,
                               q, ck, cv, kf, vf, d_pos, dst, p.batch, p.query_heads, p.kv_heads, p.capacity,
                               p.kv_begin, p.exclusive_kv_end, splits, aligned16,
                               p.page_table, p.page_table_stride, p.session,
                               tm, p.d_tree_mask, p.d_tree_kv_base);
            break;
        case KvFormat::q8_0:
            hipLaunchKernelGGL((verify_attn_global_wave_kernel<KvFormat::q8_0, UseTreeMask, false>),
                               grid, block, 0, stream,
                               q, ck, cv, kf, vf, d_pos, dst, p.batch, p.query_heads, p.kv_heads, p.capacity,
                               p.kv_begin, p.exclusive_kv_end, splits, aligned16,
                               p.page_table, p.page_table_stride, p.session,
                               tm, p.d_tree_mask, p.d_tree_kv_base);
            break;
        case KvFormat::q4_0:
            hipLaunchKernelGGL((verify_attn_global_wave_kernel<KvFormat::q4_0, UseTreeMask, false>),
                               grid, block, 0, stream,
                               q, ck, cv, kf, vf, d_pos, dst, p.batch, p.query_heads, p.kv_heads, p.capacity,
                               p.kv_begin, p.exclusive_kv_end, splits, aligned16,
                               p.page_table, p.page_table_stride, p.session,
                               tm, p.d_tree_mask, p.d_tree_kv_base);
            break;
    }
}

// ============================================================================
// 3. Fused Norms, Embedding Concat, KV Compaction & GPU SpineTree8 Kernels
// ============================================================================

__device__ __forceinline__ float load_q4_scale(const unsigned char* bp) {
    const uint16_t bits = static_cast<uint16_t>(uint32_t(bp[0]) | (uint32_t(bp[1]) << 8));
    __half_raw raw;
    raw.x = bits;
    return __half2float(__half(raw));
}

// Exact ordered 256-thread reduction tree matching src/kernels.hip & src/fast_misc.hip bitwise.
__device__ __forceinline__ float ordered_tree_root_256(const float* p) {
    const int t = threadIdx.x;
    const float a = p[t] + p[t + 128];
    const float b = p[t + 64] + p[t + 192];
    const float c = p[t + 32] + p[t + 160];
    const float d = p[t + 96] + p[t + 224];
    float total = (a + b) + (c + d);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        total += __shfl_xor(total, off, 32);
    }
    return total;
}

__global__ __launch_bounds__(256)
void embed_concat_26b_kernel(const unsigned char* __restrict__ embd_q4,
                             const uint32_t* __restrict__ d_tok,
                             const float* __restrict__ d_h_in,
                             float* __restrict__ d_xh,
                             int target_hidden, float emb_scale) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const uint32_t tok = d_tok[b];
    const bool valid = (static_cast<int32_t>(tok) >= 0);
    const int blocks = target_hidden >> 5;
    const unsigned char* row_ptr = valid ? (embd_q4 + size_t(tok) * size_t(blocks) * 18) : nullptr;
    const float* h_row = d_h_in + size_t(b) * size_t(target_hidden);
    float* xh_row = d_xh + size_t(b) * size_t(target_hidden) * 2;

    for (int c = tid; c < target_hidden; c += 256) {
        if (valid) {
            const int qb = c >> 5;
            const int rem = c & 31;
            const unsigned char* bp = row_ptr + size_t(qb) * 18;
            const float d = load_q4_scale(bp);
            const uint8_t packed = bp[2 + (rem & 15)];
            const int q = ((rem < 16) ? int(packed & 0xFu) : int(packed >> 4)) - 8;
            xh_row[c] = (d * float(q)) * emb_scale;
        } else {
            xh_row[c] = NAN;
        }
        xh_row[target_hidden + c] = h_row[c];
    }
}

template<int Cols, bool WriteFp16>
__global__ __launch_bounds__(256)
void rms_norm_26b_fixed_kernel(const float* __restrict__ x,
                               const float* __restrict__ w,
                               float* __restrict__ out,
                               _Float16* __restrict__ out_fp16,
                               int cols, float eps) {
    constexpr int kElems = Cols / 256;
    __shared__ float partial[256];
    const int t = threadIdx.x;
    const size_t base = size_t(blockIdx.x) * size_t(Cols);

    float vals[kElems];
    float total = 0.0f;
    #pragma unroll
    for (int j = 0; j < kElems; ++j) {
        vals[j] = x[base + j * 256 + t];
        total = fmaf(vals[j], vals[j], total);
    }
    partial[t] = total;
    __syncthreads();
    if (t < 32) {
        total = ordered_tree_root_256(partial);
        if (t == 0) partial[0] = rsqrtf(total / cols + eps);
    }
    __syncthreads();
    const float inv = partial[0];
    #pragma unroll
    for (int j = 0; j < kElems; ++j) {
        #pragma clang fp contract(off)
        const int col = j * 256 + t;
        const float norm = vals[j] * inv;
        const float res = w ? (norm * w[col]) : norm;
        if (out) out[base + col] = res;
        if constexpr (WriteFp16) out_fp16[base + col] = static_cast<_Float16>(res);
    }
}

__global__ __launch_bounds__(256)
void rms_norm_26b_generic_kernel(const float* __restrict__ x,
                                 const float* __restrict__ w,
                                 float* __restrict__ out,
                                 _Float16* __restrict__ out_fp16,
                                 int cols, float eps) {
    __shared__ float partial[256];
    const int t = threadIdx.x;
    const size_t base = size_t(blockIdx.x) * size_t(cols);

    float total = 0.0f;
    for (int col = t; col < cols; col += 256) {
        const float v = x[base + col];
        total = fmaf(v, v, total);
    }
    partial[t] = total;
    __syncthreads();
    if (t < 32) {
        total = ordered_tree_root_256(partial);
        if (t == 0) partial[0] = rsqrtf(total / cols + eps);
    }
    __syncthreads();
    const float inv = partial[0];
    for (int col = t; col < cols; col += 256) {
        #pragma clang fp contract(off)
        const float norm = x[base + col] * inv;
        const float res = w ? (norm * w[col]) : norm;
        if (out) out[base + col] = res;
        if (out_fp16) out_fp16[base + col] = static_cast<_Float16>(res);
    }
}

template<int Cols>
__global__ __launch_bounds__(256)
void post_attn_norm_mtp_26b_fixed_kernel(const float* __restrict__ att_proj,
                                         const float* __restrict__ w_post_attn,
                                         const float* __restrict__ res_in,
                                         const float* __restrict__ w_ffn_norm,
                                         float* res_out,
                                         float* ffn_in,
                                         int cols, float eps) {
    constexpr int kElems = Cols / 256;
    __shared__ float p0[256], p1[256];
    const int t = threadIdx.x;
    const size_t base = size_t(blockIdx.x) * size_t(Cols);

    float a[kElems], r[kElems];
    float total = 0.0f;
    #pragma unroll
    for (int j = 0; j < kElems; ++j) {
        const int col = j * 256 + t;
        a[j] = att_proj[base + col];
        r[j] = res_in[base + col];
        total = fmaf(a[j], a[j], total);
    }
    p0[t] = total;
    __syncthreads();
    if (t < 32) {
        total = ordered_tree_root_256(p0);
        if (t == 0) p0[0] = rsqrtf(total / cols + eps);
    }
    __syncthreads();
    const float inv1 = p0[0];

    total = 0.0f;
    #pragma unroll
    for (int j = 0; j < kElems; ++j) {
        #pragma clang fp contract(off)
        const int col = j * 256 + t;
        const float norm = a[j] * inv1;
        const float weighted = w_post_attn ? (norm * w_post_attn[col]) : norm;
        const float res = r[j] + weighted;
        r[j] = res;
        res_out[base + col] = res;
        total = fmaf(res, res, total);
    }
    p1[t] = total;
    __syncthreads();
    if (t < 32) {
        total = ordered_tree_root_256(p1);
        if (t == 0) p1[0] = rsqrtf(total / cols + eps);
    }
    __syncthreads();
    const float inv2 = p1[0];

    #pragma unroll
    for (int j = 0; j < kElems; ++j) {
        #pragma clang fp contract(off)
        const int col = j * 256 + t;
        const float norm = r[j] * inv2;
        ffn_in[base + col] = w_ffn_norm ? (norm * w_ffn_norm[col]) : norm;
    }
}

__global__ __launch_bounds__(256)
void post_attn_norm_mtp_26b_generic_kernel(const float* __restrict__ att_proj,
                                           const float* __restrict__ w_post_attn,
                                           const float* __restrict__ res_in,
                                           const float* __restrict__ w_ffn_norm,
                                           float* res_out,
                                           float* ffn_in,
                                           int cols, float eps) {
    __shared__ float p0[256], p1[256];
    const int t = threadIdx.x;
    const size_t base = size_t(blockIdx.x) * size_t(cols);

    float total = 0.0f;
    for (int col = t; col < cols; col += 256) {
        const float v = att_proj[base + col];
        total = fmaf(v, v, total);
    }
    p0[t] = total;
    __syncthreads();
    if (t < 32) {
        total = ordered_tree_root_256(p0);
        if (t == 0) p0[0] = rsqrtf(total / cols + eps);
    }
    __syncthreads();
    const float inv1 = p0[0];

    total = 0.0f;
    for (int col = t; col < cols; col += 256) {
        #pragma clang fp contract(off)
        const float norm = att_proj[base + col] * inv1;
        const float weighted = w_post_attn ? (norm * w_post_attn[col]) : norm;
        const float res = res_in[base + col] + weighted;
        res_out[base + col] = res;
        total = fmaf(res, res, total);
    }
    p1[t] = total;
    __syncthreads();
    if (t < 32) {
        total = ordered_tree_root_256(p1);
        if (t == 0) p1[0] = rsqrtf(total / cols + eps);
    }
    __syncthreads();
    const float inv2 = p1[0];

    for (int col = t; col < cols; col += 256) {
        #pragma clang fp contract(off)
        const float norm = res_out[base + col] * inv2;
        ffn_in[base + col] = w_ffn_norm ? (norm * w_ffn_norm[col]) : norm;
    }
}

template<int Cols>
__global__ __launch_bounds__(256)
void ffn_finish_mtp_26b_fixed_kernel(const float* __restrict__ ffn_raw,
                                     const float* __restrict__ w_post_ffw,
                                     const float* __restrict__ res_in,
                                     const float* __restrict__ w_layer_scale,
                                     const float* __restrict__ w_next_norm,
                                     float* res_out,
                                     float* next_norm_out,
                                     int cols, float eps) {
    constexpr int kElems = Cols / 256;
    __shared__ float p0[256], p1[256];
    const int t = threadIdx.x;
    const size_t base = size_t(blockIdx.x) * size_t(Cols);
    const float sc = w_layer_scale ? w_layer_scale[0] : 1.0f;

    float f[kElems], r[kElems];
    float total = 0.0f;
    #pragma unroll
    for (int j = 0; j < kElems; ++j) {
        const int col = j * 256 + t;
        f[j] = ffn_raw[base + col];
        r[j] = res_in[base + col];
        total = fmaf(f[j], f[j], total);
    }
    p0[t] = total;
    __syncthreads();
    if (t < 32) {
        total = ordered_tree_root_256(p0);
        if (t == 0) p0[0] = rsqrtf(total / cols + eps);
    }
    __syncthreads();
    const float inv1 = p0[0];

    const bool do_next = (w_next_norm != nullptr && next_norm_out != nullptr);
    float y[kElems];
    total = 0.0f;
    #pragma unroll
    for (int j = 0; j < kElems; ++j) {
        #pragma clang fp contract(off)
        const int col = j * 256 + t;
        const float norm = f[j] * inv1;
        const float weighted = w_post_ffw ? (norm * w_post_ffw[col]) : norm;
        const float combined = r[j] + weighted;
        const float out_v = w_layer_scale ? (combined * sc) : combined;
        y[j] = out_v;
        res_out[base + col] = out_v;
        if (do_next) total = fmaf(out_v, out_v, total);
    }
    if (do_next) {
        p1[t] = total;
        __syncthreads();
        if (t < 32) {
            total = ordered_tree_root_256(p1);
            if (t == 0) p1[0] = rsqrtf(total / cols + eps);
        }
        __syncthreads();
        const float inv2 = p1[0];
        #pragma unroll
        for (int j = 0; j < kElems; ++j) {
            #pragma clang fp contract(off)
            const int col = j * 256 + t;
            const float norm = y[j] * inv2;
            next_norm_out[base + col] = norm * w_next_norm[col];
        }
    }
}

__global__ __launch_bounds__(256)
void ffn_finish_mtp_26b_generic_kernel(const float* __restrict__ ffn_raw,
                                       const float* __restrict__ w_post_ffw,
                                       const float* __restrict__ res_in,
                                       const float* __restrict__ w_layer_scale,
                                       const float* __restrict__ w_next_norm,
                                       float* res_out,
                                       float* next_norm_out,
                                       int cols, float eps) {
    __shared__ float p0[256], p1[256];
    const int t = threadIdx.x;
    const size_t base = size_t(blockIdx.x) * size_t(cols);
    const float sc = w_layer_scale ? w_layer_scale[0] : 1.0f;

    float total = 0.0f;
    for (int col = t; col < cols; col += 256) {
        const float v = ffn_raw[base + col];
        total = fmaf(v, v, total);
    }
    p0[t] = total;
    __syncthreads();
    if (t < 32) {
        total = ordered_tree_root_256(p0);
        if (t == 0) p0[0] = rsqrtf(total / cols + eps);
    }
    __syncthreads();
    const float inv1 = p0[0];

    const bool do_next = (w_next_norm != nullptr && next_norm_out != nullptr);
    total = 0.0f;
    for (int col = t; col < cols; col += 256) {
        #pragma clang fp contract(off)
        const float norm = ffn_raw[base + col] * inv1;
        const float weighted = w_post_ffw ? (norm * w_post_ffw[col]) : norm;
        const float combined = res_in[base + col] + weighted;
        const float out_v = w_layer_scale ? (combined * sc) : combined;
        res_out[base + col] = out_v;
        if (do_next) total = fmaf(out_v, out_v, total);
    }
    if (do_next) {
        p1[t] = total;
        __syncthreads();
        if (t < 32) {
            total = ordered_tree_root_256(p1);
            if (t == 0) p1[0] = rsqrtf(total / cols + eps);
        }
        __syncthreads();
        const float inv2 = p1[0];
        for (int col = t; col < cols; col += 256) {
            #pragma clang fp contract(off)
            const float norm = res_out[base + col] * inv2;
            next_norm_out[base + col] = norm * w_next_norm[col];
        }
    }
}

// Bit-exact match to src/fast_misc.hip::post_attention_norm_three with optional FP16 dense output.
template<bool WriteFp16>
__global__ __launch_bounds__(256)
void post_attn_norm_three_2816_kernel(const float* att_proj,
                                      const float* res_in,
                                      const float* __restrict__ w_post_attn,
                                      const float* __restrict__ w_ffn_norm,
                                      const float* __restrict__ w_pre_ffw2,
                                      const float* __restrict__ w_router_scale,
                                      float* res_out,
                                      float* dense_in,
                                      _Float16* dense_in_fp16,
                                      float* moe_in,
                                      float* router_in,
                                      int cols, float eps, float router_scalar) {
    __shared__ float partial0[256], partial1[256];
    const int t = threadIdx.x;
    const size_t base = size_t(blockIdx.x) * size_t(cols);
    float v[11], r[11], p[11], d[11], m[11], router[11];
    float total = 0.0f;

    #pragma unroll
    for (int j = 0; j < 11; ++j) {
        const int col = j * 256 + t;
        v[j] = att_proj[base + col];
        r[j] = res_in[base + col];
        p[j] = w_post_attn[col];
        total = fmaf(v[j], v[j], total);
    }
    partial0[t] = total;
    __syncthreads();
    if (t < 32) {
        total = ordered_tree_root_256(partial0);
        if (t == 0) partial0[0] = rsqrtf(total / cols + eps);
    }
    __syncthreads();
    float inv = partial0[0];
    total = 0.0f;

    #pragma unroll
    for (int j = 0; j < 11; ++j) {
        const int col = j * 256 + t;
        d[j] = w_ffn_norm[col];
        m[j] = w_pre_ffw2[col];
        router[j] = w_router_scale[col];
    }
    #pragma unroll
    for (int j = 0; j < 11; ++j) {
        #pragma clang fp contract(off)
        const int col = j * 256 + t;
        const float normalized = v[j] * inv;
        const float weighted = normalized * p[j];
        v[j] = r[j] + weighted;
        res_out[base + col] = v[j];
        total = fmaf(v[j], v[j], total);
    }
    partial1[t] = total;
    __syncthreads();
    if (t < 32) {
        total = ordered_tree_root_256(partial1);
        if (t == 0) partial1[0] = rsqrtf(total / cols + eps);
    }
    __syncthreads();
    inv = partial1[0];

    #pragma unroll
    for (int j = 0; j < 11; ++j) {
        #pragma clang fp contract(off)
        const int col = j * 256 + t;
        const float normalized = v[j] * inv;
        const float d_val = normalized * d[j];
        dense_in[base + col] = d_val;
        if constexpr (WriteFp16) dense_in_fp16[base + col] = static_cast<_Float16>(d_val);
        moe_in[base + col] = normalized * m[j];
        const float scaled = normalized * router_scalar;
        router_in[base + col] = scaled * router[j];
    }
}

__global__ __launch_bounds__(256)
void post_attn_norm_three_generic_kernel(const float* att_proj,
                                         const float* res_in,
                                         const float* __restrict__ w_post_attn,
                                         const float* __restrict__ w_ffn_norm,
                                         const float* __restrict__ w_pre_ffw2,
                                         const float* __restrict__ w_router_scale,
                                         float* res_out,
                                         float* dense_in,
                                         _Float16* dense_in_fp16,
                                         float* moe_in,
                                         float* router_in,
                                         int cols, float eps, float router_scalar) {
    __shared__ float partial0[256], partial1[256];
    const int t = threadIdx.x;
    const size_t base = size_t(blockIdx.x) * size_t(cols);

    float total = 0.0f;
    for (int col = t; col < cols; col += 256) {
        const float a = att_proj[base + col];
        total = fmaf(a, a, total);
    }
    partial0[t] = total;
    __syncthreads();
    if (t < 32) {
        total = ordered_tree_root_256(partial0);
        if (t == 0) partial0[0] = rsqrtf(total / cols + eps);
    }
    __syncthreads();
    float inv = partial0[0];

    total = 0.0f;
    for (int col = t; col < cols; col += 256) {
        #pragma clang fp contract(off)
        const float normalized = att_proj[base + col] * inv;
        const float weighted = normalized * w_post_attn[col];
        const float res = res_in[base + col] + weighted;
        res_out[base + col] = res;
        total = fmaf(res, res, total);
    }
    partial1[t] = total;
    __syncthreads();
    if (t < 32) {
        total = ordered_tree_root_256(partial1);
        if (t == 0) partial1[0] = rsqrtf(total / cols + eps);
    }
    __syncthreads();
    inv = partial1[0];

    for (int col = t; col < cols; col += 256) {
        #pragma clang fp contract(off)
        const float normalized = res_out[base + col] * inv;
        const float d_val = normalized * w_ffn_norm[col];
        dense_in[base + col] = d_val;
        if (dense_in_fp16) dense_in_fp16[base + col] = static_cast<_Float16>(d_val);
        moe_in[base + col] = normalized * w_pre_ffw2[col];
        const float scaled = normalized * router_scalar;
        router_in[base + col] = scaled * w_router_scale[col];
    }
}

// Bit-exact match to 26B's MoE expert reduce + post_ffw_norm_1 (dense) + post_ffw_norm_2 (moe) +
// post_ffw_norm (combined) + residual + layer_output_scale + optional next_norm (+ optional FP16).
template<bool HasNext, bool WriteFp16>
__global__ __launch_bounds__(256)
void moe_reduce_ffn_finish_2816_kernel(const float* __restrict__ exdown_scaled,
                                       const float* __restrict__ route_weights,
                                       const float* dense_raw,
                                       const float* res_in,
                                       const float* __restrict__ w_post1,
                                       const float* __restrict__ w_post2,
                                       const float* __restrict__ w_post_ffw,
                                       const float* __restrict__ w_layer_scale,
                                       const float* __restrict__ w_next_norm,
                                       float* res_out,
                                       float* next_norm_out,
                                       _Float16* next_norm_fp16,
                                       int top_k, int cols, float eps) {
    __shared__ float dp[256], mp[256];
    const int t = threadIdx.x;
    const size_t row = blockIdx.x;
    const size_t base = row * size_t(cols);

    float dense[11], moe[11];
    float ds = 0.0f, ms = 0.0f;
    #pragma unroll
    for (int j = 0; j < 11; ++j) {
        const int col = j * 256 + t;
        dense[j] = dense_raw[base + col];
        {
            #pragma clang fp contract(off)
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                acc = fmaf(route_weights[row * size_t(top_k) + k],
                           exdown_scaled[(row * size_t(top_k) + k) * size_t(cols) + col],
                           acc);
            }
            moe[j] = acc;
        }
        ds = fmaf(dense[j], dense[j], ds);
        ms = fmaf(moe[j], moe[j], ms);
    }
    dp[t] = ds;
    mp[t] = ms;
    __syncthreads();
    if (t < 32) {
        ds = ordered_tree_root_256(dp);
        ms = ordered_tree_root_256(mp);
        if (t == 0) {
            dp[0] = rsqrtf(ds / cols + eps);
            mp[0] = rsqrtf(ms / cols + eps);
        }
    }
    __syncthreads();
    const float di = dp[0];
    const float mi = mp[0];

    float combined[11];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 11; ++j) {
        #pragma clang fp contract(off)
        const int col = j * 256 + t;
        const float dn = dense[j] * di;
        const float dw = dn * w_post1[col];
        const float mn = moe[j] * mi;
        const float mw = mn * w_post2[col];
        combined[j] = dw + mw;
        sum = fmaf(combined[j], combined[j], sum);
    }
    __syncthreads();
    dp[t] = sum;
    __syncthreads();
    if (t < 32) {
        sum = ordered_tree_root_256(dp);
        if (t == 0) dp[0] = rsqrtf(sum / cols + eps);
    }
    __syncthreads();
    float inv = dp[0];
    const float sc = w_layer_scale ? w_layer_scale[0] : 1.0f;
    sum = 0.0f;

    #pragma unroll
    for (int j = 0; j < 11; ++j) {
        #pragma clang fp contract(off)
        const int col = j * 256 + t;
        const float n = combined[j] * inv;
        const float weighted = n * w_post_ffw[col];
        const float added = res_in[base + col] + weighted;
        const float scaled = w_layer_scale ? (added * sc) : added;
        res_out[base + col] = scaled;
        if constexpr (HasNext) {
            combined[j] = scaled;
            sum = fmaf(scaled, scaled, sum);
        } else if constexpr (WriteFp16) {
            next_norm_fp16[base + col] = static_cast<_Float16>(scaled);
        }
    }
    if constexpr (HasNext) {
        __syncthreads();
        dp[t] = sum;
        __syncthreads();
        if (t < 32) {
            sum = ordered_tree_root_256(dp);
            if (t == 0) dp[0] = rsqrtf(sum / cols + eps);
        }
        __syncthreads();
        inv = dp[0];
        #pragma unroll
        for (int j = 0; j < 11; ++j) {
            #pragma clang fp contract(off)
            const int col = j * 256 + t;
            const float normalized = combined[j] * inv;
            const float nn = normalized * w_next_norm[col];
            next_norm_out[base + col] = nn;
            if constexpr (WriteFp16) next_norm_fp16[base + col] = static_cast<_Float16>(nn);
        }
    }
}

__global__ __launch_bounds__(256)
void moe_reduce_ffn_finish_generic_kernel(const float* __restrict__ exdown_scaled,
                                          const float* __restrict__ route_weights,
                                          const float* dense_raw,
                                          const float* res_in,
                                          const float* __restrict__ w_post1,
                                          const float* __restrict__ w_post2,
                                          const float* __restrict__ w_post_ffw,
                                          const float* __restrict__ w_layer_scale,
                                          const float* __restrict__ w_next_norm,
                                          float* res_out,
                                          float* next_norm_out,
                                          _Float16* next_norm_fp16,
                                          int top_k, int cols, float eps) {
    __shared__ float dp[256], mp[256];
    const int t = threadIdx.x;
    const size_t row = blockIdx.x;
    const size_t base = row * size_t(cols);

    float ds = 0.0f, ms = 0.0f;
    for (int col = t; col < cols; col += 256) {
        const float dval = dense_raw[base + col];
        float mval = 0.0f;
        {
            #pragma clang fp contract(off)
            for (int k = 0; k < top_k; ++k) {
                mval = fmaf(route_weights[row * size_t(top_k) + k],
                            exdown_scaled[(row * size_t(top_k) + k) * size_t(cols) + col],
                            mval);
            }
        }
        ds = fmaf(dval, dval, ds);
        ms = fmaf(mval, mval, ms);
    }
    dp[t] = ds;
    mp[t] = ms;
    __syncthreads();
    if (t < 32) {
        ds = ordered_tree_root_256(dp);
        ms = ordered_tree_root_256(mp);
        if (t == 0) {
            dp[0] = rsqrtf(ds / cols + eps);
            mp[0] = rsqrtf(ms / cols + eps);
        }
    }
    __syncthreads();
    const float di = dp[0];
    const float mi = mp[0];

    float sum = 0.0f;
    for (int col = t; col < cols; col += 256) {
        #pragma clang fp contract(off)
        const float dval = dense_raw[base + col];
        float mval = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            mval = fmaf(route_weights[row * size_t(top_k) + k],
                        exdown_scaled[(row * size_t(top_k) + k) * size_t(cols) + col],
                        mval);
        }
        const float comb = (dval * di) * w_post1[col] + (mval * mi) * w_post2[col];
        sum = fmaf(comb, comb, sum);
    }
    __syncthreads();
    dp[t] = sum;
    __syncthreads();
    if (t < 32) {
        sum = ordered_tree_root_256(dp);
        if (t == 0) dp[0] = rsqrtf(sum / cols + eps);
    }
    __syncthreads();
    float inv = dp[0];
    const float sc = w_layer_scale ? w_layer_scale[0] : 1.0f;
    const bool do_next = (w_next_norm != nullptr && next_norm_out != nullptr);
    sum = 0.0f;
    for (int col = t; col < cols; col += 256) {
        #pragma clang fp contract(off)
        const float dval = dense_raw[base + col];
        float mval = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            mval = fmaf(route_weights[row * size_t(top_k) + k],
                        exdown_scaled[(row * size_t(top_k) + k) * size_t(cols) + col],
                        mval);
        }
        const float comb = (dval * di) * w_post1[col] + (mval * mi) * w_post2[col];
        const float added = res_in[base + col] + (comb * inv) * w_post_ffw[col];
        const float scaled = w_layer_scale ? (added * sc) : added;
        res_out[base + col] = scaled;
        if (do_next) sum = fmaf(scaled, scaled, sum);
        else if (next_norm_fp16) next_norm_fp16[base + col] = static_cast<_Float16>(scaled);
    }
    if (do_next) {
        __syncthreads();
        dp[t] = sum;
        __syncthreads();
        if (t < 32) {
            sum = ordered_tree_root_256(dp);
            if (t == 0) dp[0] = rsqrtf(sum / cols + eps);
        }
        __syncthreads();
        inv = dp[0];
        for (int col = t; col < cols; col += 256) {
            #pragma clang fp contract(off)
            const float nn = (res_out[base + col] * inv) * w_next_norm[col];
            next_norm_out[base + col] = nn;
            if (next_norm_fp16) next_norm_fp16[base + col] = static_cast<_Float16>(nn);
        }
    }
}

// ============================================================================
// 4. Race-Free Dual-KV Slot Compaction (num_moves <= 7, up to 32 layers/launch)
// ============================================================================

struct CompactLayersChunk {
    void* k[32];
    void* v[32];
    uint8_t is_global[32];
    int count;
};

struct CompactMoves7 {
    uint32_t src_off[7];
    uint32_t dst_off[7];
    int count;
};

__global__ __launch_bounds__(256)
void compact_kv_slots_26b_kernel(CompactLayersChunk layers,
                                 CompactMoves7 moves,
                                 size_t loc_k_bytes, size_t loc_v_bytes,
                                 size_t glob_k_bytes, size_t glob_v_bytes,
                                 uint32_t local_cap, uint32_t global_cap,
                                 const int32_t* __restrict__ page_table,
                                 uint32_t page_table_stride, uint32_t session,
                                 uint32_t pos0) {
    const int idx = blockIdx.x;
    const int layer_i = idx >> 1;
    const bool is_v = (idx & 1) != 0;
    if (layer_i >= layers.count) return;

    unsigned char* buf = static_cast<unsigned char*>(is_v ? layers.v[layer_i] : layers.k[layer_i]);
    if (!buf) return;

    const bool is_global = (layers.is_global[layer_i] != 0u);
    const size_t tok_bytes = is_global
        ? (is_v ? glob_v_bytes : glob_k_bytes)
        : (is_v ? loc_v_bytes  : loc_k_bytes);
    const int32_t* __restrict__ pt = (is_global && page_table)
        ? (page_table + size_t(session) * page_table_stride)
        : nullptr;
    const int tid = threadIdx.x;

    for (int m = 0; m < moves.count; ++m) {
        const uint32_t src_pos = pos0 + moves.src_off[m];
        const uint32_t dst_pos = pos0 + moves.dst_off[m];
        if (src_pos == dst_pos) continue;

        uint32_t src_slot = 0u, dst_slot = 0u;
        if (is_global) {
            if (pt) {
                src_slot = (uint32_t(pt[src_pos >> kKvPageShift]) << kKvPageShift) | (src_pos & kKvPageMask);
                dst_slot = (uint32_t(pt[dst_pos >> kKvPageShift]) << kKvPageShift) | (dst_pos & kKvPageMask);
            } else {
                if (src_pos >= global_cap || dst_pos >= global_cap) break;
                src_slot = src_pos;
                dst_slot = dst_pos;
            }
        } else {
            src_slot = src_pos % local_cap;
            dst_slot = dst_pos % local_cap;
        }

        const unsigned char* src = buf + size_t(src_slot) * tok_bytes;
        unsigned char* dst = buf + size_t(dst_slot) * tok_bytes;
        if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) | tok_bytes) & 15u) == 0u) {
            const size_t n16 = tok_bytes >> 4;
            const auto* s16 = reinterpret_cast<const uint4*>(src);
            auto* d16 = reinterpret_cast<uint4*>(dst);
            for (size_t j = tid; j < n16; j += 256) d16[j] = s16[j];
        } else {
            for (size_t j = tid; j < tok_bytes; j += 256) dst[j] = src[j];
        }
        __syncthreads();
    }
}

// ============================================================================
// 5. HIP-Graph-Safe GPU SpineTree8 (B <= 8) State Machine
// ============================================================================

struct alignas(16) Top2Prob26BInternal {
    int32_t id0;
    int32_t id1;
    float p0;
    float p1;
    float l0;
    float l1;
    uint32_t bad;
    uint32_t _pad;
};
static_assert(sizeof(Top2Prob26BInternal) == 32, "Top2Prob26B layout must be exactly 32 bytes");
static_assert(offsetof(Top2Prob26BInternal, id0) == 0, "Top2Prob26B::id0 offset mismatch");
static_assert(offsetof(Top2Prob26BInternal, id1) == 4, "Top2Prob26B::id1 offset mismatch");
static_assert(offsetof(Top2Prob26BInternal, p0) == 8, "Top2Prob26B::p0 offset mismatch");
static_assert(offsetof(Top2Prob26BInternal, p1) == 12, "Top2Prob26B::p1 offset mismatch");
static_assert(offsetof(Top2Prob26BInternal, l0) == 16, "Top2Prob26B::l0 offset mismatch");
static_assert(offsetof(Top2Prob26BInternal, l1) == 20, "Top2Prob26B::l1 offset mismatch");
static_assert(offsetof(Top2Prob26BInternal, bad) == 24, "Top2Prob26B::bad offset mismatch");
static_assert(offsetof(Top2Prob26BInternal, _pad) == 28, "Top2Prob26B::_pad offset mismatch");

__global__ __launch_bounds__(256)
void mtp_spine_tree8_init_26b_kernel(SpineTree8State26B* __restrict__ st,
                                     const Top2Prob26BInternal* __restrict__ d_top2_d0,
                                     uint32_t root_tok, uint32_t pos0, float branch_min_prob,
                                     const float* __restrict__ d_h_d0,
                                     float* __restrict__ d_h_next_pair,
                                     int target_hidden) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        const Top2Prob26BInternal d0 = d_top2_d0[0];
        const bool bad0 = (d0.bad != 0u) || (d0.id0 < 0);
        const uint32_t tok1 = bad0 ? 0u : static_cast<uint32_t>(d0.id0);
        const bool can_branch = (!bad0) && (d0.id1 >= 0) && (d0.id1 != d0.id0) &&
                                __builtin_isfinite(d0.p1) && (d0.p1 > 0.0f) &&
                                (d0.p1 >= branch_min_prob);

        st->pos0 = pos0;
        st->any_bad = bad0 ? 1u : 0u;
        st->branch_min_prob = branch_min_prob;

        // Node 0: root
        st->tokens[0] = root_tok;
        st->positions[0] = pos0;
        st->parent[0] = -1;
        st->tree_mask[0] = static_cast<uint16_t>(1u << 0);

        // Node 1: greedy spine child (d0.id0)
        st->tokens[1] = tok1;
        st->positions[1] = pos0 + 1u;
        st->parent[1] = 0;
        st->tree_mask[1] = static_cast<uint16_t>((1u << 0) | (1u << 1));

        uint32_t count = 2u;
        if (can_branch) {
            const uint32_t tok2 = static_cast<uint32_t>(d0.id1);
            st->tokens[2] = tok2;
            st->positions[2] = pos0 + 1u;
            st->parent[2] = 0;
            st->tree_mask[2] = static_cast<uint16_t>((1u << 0) | (1u << 2));
            count = 3u;

            st->active_batch = 2u;
            st->cur_tok[0] = tok1;
            st->cur_tok[1] = tok2;
            st->cur_node[0] = 1;
            st->cur_node[1] = 2;
            st->cur_depth[0] = 1u;
            st->cur_depth[1] = 1u;
        } else {
            st->active_batch = 1u;
            st->cur_tok[0] = tok1;
            st->cur_tok[1] = tok1;
            st->cur_node[0] = 1;
            st->cur_node[1] = 1;
            st->cur_depth[0] = 1u;
            st->cur_depth[1] = 1u;
        }
        st->node_count = count;

        for (uint32_t i = count; i < 8u; ++i) {
            st->tokens[i] = 0u;
            st->positions[i] = pos0;
            st->parent[i] = -1;
            st->tree_mask[i] = 0u;
        }
    }

    if (d_h_d0 && d_h_next_pair && target_hidden > 0) {
        float* dst0 = d_h_next_pair;
        float* dst1 = d_h_next_pair + size_t(target_hidden);
        for (int c = tid; c < target_hidden; c += 256) {
            const float h = d_h_d0[c];
            dst0[c] = h;
            dst1[c] = h;
        }
    }
}

__global__ __launch_bounds__(256)
void mtp_spine_tree8_step_26b_kernel(SpineTree8State26B* __restrict__ st,
                                     const Top2Prob26BInternal* __restrict__ d_top2,
                                     int depth, bool final_depth,
                                     const float* __restrict__ d_h_out_pair,
                                     float* __restrict__ d_h_next_pair,
                                     int target_hidden) {
    __shared__ int s_branch_src_slot;
    const int tid = threadIdx.x;
    if (tid == 0) {
        s_branch_src_slot = 0;
        const uint32_t prev_active = st->active_batch;
        const int32_t p0 = st->cur_node[0];
        const int32_t p1 = st->cur_node[1];
        const Top2Prob26BInternal t0 = d_top2[0];
        const bool has_slot1 = (prev_active >= 2u);
        const Top2Prob26BInternal t1 = has_slot1 ? d_top2[1] : Top2Prob26BInternal{-1, -1, 0.0f, 0.0f, 0.0f, 0.0f, 0u, 0u};

        const bool bad0 = (t0.bad != 0u) || (t0.id0 < 0);
        const bool bad1 = has_slot1 && (t1.bad != 0u);
        if (bad0 || bad1) st->any_bad = 1u;

        uint32_t count = st->node_count;
        const uint32_t child_depth = static_cast<uint32_t>(depth + 1);
        const uint32_t child_pos = st->pos0 + child_depth;
        const float min_p = st->branch_min_prob;

        // Always promote slot0.id0 as the next greedy spine node (preserves exact Linear spine!).
        int32_t new_spine_node = p0;
        uint32_t new_spine_tok = st->cur_tok[0];
        if (count < 8u && p0 >= 0 && p0 < 8) {
            new_spine_tok = bad0 ? 0u : static_cast<uint32_t>(t0.id0);
            const uint32_t idx = count++;
            st->tokens[idx] = new_spine_tok;
            st->positions[idx] = child_pos;
            st->parent[idx] = p0;
            st->tree_mask[idx] = static_cast<uint16_t>(st->tree_mask[p0] | (1u << idx));
            new_spine_node = static_cast<int32_t>(idx);
        }

        // Reserve slots for remaining future spine depths (K=5 -> depths 0..4).
        const uint32_t reserved_spine = final_depth ? 0u : ((depth < 4) ? static_cast<uint32_t>(4 - depth) : 0u);
        const uint32_t free_for_branch = (count + reserved_spine < 8u) ? (8u - count - reserved_spine) : 0u;

        struct Cand {
            int32_t parent;
            uint32_t tok;
            float prob;
            int src_slot;
            int valid;
            int order;
        };
        auto make_cand = [&](int32_t parent_node, int32_t id, float prob, uint32_t bad,
                             int src_slot, bool enabled, int order) -> Cand {
            const bool ok = enabled && (bad == 0u) && (id >= 0) && (parent_node >= 0) && (parent_node < 8) &&
                            __builtin_isfinite(prob) && (prob > 0.0f) && (prob >= min_p);
            return Cand{
                parent_node,
                ok ? static_cast<uint32_t>(id) : 0u,
                ok ? prob : -1.0f,
                src_slot,
                ok ? 1 : 0,
                order
            };
        };

        Cand c[3] = {
            make_cand(p0, t0.id1, t0.p1, t0.bad, 0, (!bad0) && (t0.id1 != t0.id0), 0),
            make_cand(p1, t1.id0, t1.p0, t1.bad, 1, has_slot1 && (!bad1), 1),
            make_cand(p1, t1.id1, t1.p1, t1.bad, 1, has_slot1 && (!bad1) && (t1.id1 != t1.id0), 2),
        };
        auto better = [](const Cand& a, const Cand& b) -> bool {
            if (a.valid != b.valid) return a.valid > b.valid;
            if (a.prob != b.prob) return a.prob > b.prob;
            return a.order < b.order;
        };
        if (better(c[1], c[0])) { Cand tmp = c[0]; c[0] = c[1]; c[1] = tmp; }
        if (better(c[2], c[1])) { Cand tmp = c[1]; c[1] = c[2]; c[2] = tmp; }
        if (better(c[1], c[0])) { Cand tmp = c[0]; c[0] = c[1]; c[1] = tmp; }

        int32_t new_branch_node = new_spine_node;
        uint32_t new_branch_tok = new_spine_tok;
        bool added_branch = false;

        if (free_for_branch >= 1u && c[0].valid && count < 8u) {
            const uint32_t idx1 = count++;
            st->tokens[idx1] = c[0].tok;
            st->positions[idx1] = child_pos;
            st->parent[idx1] = c[0].parent;
            st->tree_mask[idx1] = static_cast<uint16_t>(st->tree_mask[c[0].parent] | (1u << idx1));
            new_branch_node = static_cast<int32_t>(idx1);
            new_branch_tok = c[0].tok;
            s_branch_src_slot = c[0].src_slot;
            added_branch = true;
        }
        if (final_depth && free_for_branch >= 2u && c[1].valid && count < 8u) {
            const uint32_t idx2 = count++;
            st->tokens[idx2] = c[1].tok;
            st->positions[idx2] = child_pos;
            st->parent[idx2] = c[1].parent;
            st->tree_mask[idx2] = static_cast<uint16_t>(st->tree_mask[c[1].parent] | (1u << idx2));
        }

        st->node_count = count;
        st->cur_tok[0] = new_spine_tok;
        st->cur_node[0] = new_spine_node;
        st->cur_depth[0] = child_depth;

        const bool can_branch_next = (!final_depth) && added_branch && (count + reserved_spine < 8u);
        if (can_branch_next) {
            st->active_batch = 2u;
            st->cur_tok[1] = new_branch_tok;
            st->cur_node[1] = new_branch_node;
            st->cur_depth[1] = child_depth;
        } else {
            st->active_batch = 1u;
            st->cur_tok[1] = new_spine_tok;
            st->cur_node[1] = new_spine_node;
            st->cur_depth[1] = child_depth;
            s_branch_src_slot = 0;
        }
    }
    __syncthreads();

    if (!final_depth && d_h_out_pair && d_h_next_pair && target_hidden > 0) {
        const float* src0 = d_h_out_pair;
        const float* src1 = d_h_out_pair + size_t(s_branch_src_slot) * size_t(target_hidden);
        float* dst0 = d_h_next_pair;
        float* dst1 = d_h_next_pair + size_t(target_hidden);
        for (int c = tid; c < target_hidden; c += 256) {
            dst0[c] = src0[c];
            dst1[c] = src1[c];
        }
    }
}

} // namespace

// ============================================================================
// Public API Definitions (g4::gpu::m26b)
// ============================================================================

int verify_attn_26b_splits(const Attn26BParams& p) {
    if (p.splits > 0) {
        require(p.splits <= 72, "verify_attn_26b_splits: splits must be in 1..72");
        return p.splits;
    }
    const int kvh = std::max(1, p.kv_heads);
    const int batch = std::max(1, p.batch);
    if (p.window > 0) {
        const uint32_t bound = (p.position_upper_bound > 0)
            ? std::min(p.window, p.position_upper_bound)
            : p.window;
        if (bound <= 128u) return 1;
        // Exact RX 7900 XTX (96 CU) wave balance: kvh=8 -> 12 splits (96 CTAs), kvh=4 -> 24, kvh<=2 -> 48.
        const int max_sp = (kvh >= 8) ? 12 : (kvh >= 4 ? 24 : 48);
        return std::min(max_sp, std::max(1, int((bound + 63u) / 64u)));
    }
    const uint32_t bound = (p.position_upper_bound > 0) ? p.position_upper_bound : p.capacity;
    if (bound <= 256u) return 1;

    // Global D=512 (26B: KVH=2, G=8): avoid wave quantization on 96 CUs AND keep workspace bounded.
    if (batch == 1) {
        const int max_sp = (kvh <= 1) ? 72 : (kvh <= 2 ? 48 : 36);
        return std::min(max_sp, std::max(1, int((bound + 127u) / 128u)));
    }
    const int g = (p.query_heads > 0 && kvh > 0) ? (p.query_heads / kvh) : 8;
    const int total_q = batch * g;
    if (total_q <= 32) {
        // MaxQ=32 (B=2..4, 20.9 KB LDS -> 6 CTAs/WGP): 48 splits x 2 KVH = 96 CTAs = 1.0 CTA/CU!
        const int max_sp = (kvh <= 1) ? 72 : (kvh <= 2 ? 48 : 36);
        const int capped = std::min(max_sp, std::max(1, 256 / batch));
        return std::min(capped, std::max(1, int((bound + 127u) / 128u)));
    }
    // MaxQ=64 (B=5..8, 25.2 KB LDS -> 4-5 CTAs/WGP): 48 splits @ B=5 (96 CTAs), 32..48 @ B=6..8.
    const int max_sp = (kvh <= 1) ? 64 : (kvh <= 2 ? 48 : 24);
    const int capped = std::min(max_sp, std::max(1, 256 / batch));
    return std::min(capped, std::max(1, int((bound + 127u) / 128u)));
}

size_t verify_attn_26b_ws_bytes(const Attn26BParams& p) {
    const int splits = verify_attn_26b_splits(p);
    if (splits <= 1) return 0;
    return size_t(p.batch) * size_t(p.query_heads) * size_t(splits) * size_t(p.head_dim + 2) * sizeof(float);
}

void qkv_norm_rope_kvstore_verify_26b(
    float* q, float* k, float* v, const float* w_q_norm, const float* w_k_norm,
    const float* rope_freqs,
    void* cache_k, void* cache_v, KvFormat k_fmt, KvFormat v_fmt,
    const uint32_t* d_positions, const uint32_t* d_kv_slot_base,
    int batch, int query_heads, int kv_heads, int head_dim, uint32_t capacity,
    bool ring, bool copy_v_from_k, float eps, double rope_base,
    const int32_t* page_table, uint32_t page_table_stride, uint32_t session,
    hipStream_t stream) {
    require(k && cache_k && cache_v && d_positions, "qkv_norm_rope_kvstore_verify_26b: null pointer");
    require(copy_v_from_k || v != nullptr, "qkv_norm_rope_kvstore_verify_26b: v is null without copy_v_from_k");
    require(batch >= 1 && batch <= kMaxVerifyBatch26B, "qkv_norm_rope_kvstore_verify_26b: batch must be in 1..8");
    require(query_heads > 0 && kv_heads > 0, "qkv_norm_rope_kvstore_verify_26b: invalid head counts");
    require(head_dim == 256 || head_dim == 512, "qkv_norm_rope_kvstore_verify_26b: head_dim must be 256 or 512");
    require(!page_table || !ring, "qkv_norm_rope_kvstore_verify_26b: paged KV requires ring==false");
    require(page_table != nullptr || capacity > 0u, "qkv_norm_rope_kvstore_verify_26b: capacity must be > 0");
    require(std::isfinite(eps) && eps > 0.0f && std::isfinite(rope_base) && rope_base > 0.0,
            "qkv_norm_rope_kvstore_verify_26b: invalid eps or rope_base");

    const int total_h = query_heads + (copy_v_from_k ? kv_heads : (2 * kv_heads));
    const int rope_mode = classify_rope_mode(rope_base, head_dim);
    const double neg_2_over_dim_log_base = (-2.0 / double(head_dim)) * std::log(rope_base);
    const bool aligned16_k = (reinterpret_cast<uintptr_t>(cache_k) & 15u) == 0u;
    const bool aligned16_v = (reinterpret_cast<uintptr_t>(cache_v) & 15u) == 0u;

    const dim3 grid(static_cast<unsigned>(batch), static_cast<unsigned>((total_h + 3) / 4));
    hipLaunchKernelGGL(qkv_norm_rope_kvstore_verify_26b_kernel, grid, dim3(128), 0, stream,
                       q, k, v, w_q_norm, w_k_norm, rope_freqs,
                       static_cast<unsigned char*>(cache_k), static_cast<unsigned char*>(cache_v),
                       k_fmt, v_fmt, d_positions, d_kv_slot_base,
                       query_heads, kv_heads, head_dim, capacity, ring, copy_v_from_k,
                       eps, rope_mode, neg_2_over_dim_log_base, aligned16_k, aligned16_v,
                       page_table, page_table_stride, session);
    check_hip(hipGetLastError());
}

void verify_attn_local_26b(const float* q, const void* cache_k, const void* cache_v,
                           KvFormat k_fmt, KvFormat v_fmt, const uint32_t* d_positions,
                           float* out, void* ws, size_t ws_bytes, const Attn26BParams& p,
                           hipStream_t stream) {
    require(q && cache_k && cache_v && d_positions && out, "verify_attn_local_26b: null pointer");
    require(p.batch >= 1 && p.batch <= kMaxVerifyBatch26B, "verify_attn_local_26b: batch must be in 1..8");
    require(p.head_dim == 256, "verify_attn_local_26b: head_dim must be 256");
    require(p.kv_heads > 0 && p.query_heads > 0 && (p.query_heads % p.kv_heads) == 0 &&
            (p.query_heads / p.kv_heads) <= 8,
            "verify_attn_local_26b: invalid head geometry (expected 1 <= G <= 8)");
    require(p.capacity > 0u, "verify_attn_local_26b: capacity must be > 0");

    const bool use_tree_mask = (p.d_tree_mask != nullptr) || has_any_host_tree_mask(p);
    if (use_tree_mask) {
        require(!p.exclusive_kv_end, "verify_attn_local_26b: tree_mask requires !exclusive_kv_end");
    }

    const int splits = verify_attn_26b_splits(p);
    const size_t need = verify_attn_26b_ws_bytes(p);
    if (splits > 1) {
        require(ws != nullptr && ws_bytes >= need, "verify_attn_local_26b: workspace too small");
    }

    float* dst = (splits == 1) ? out : static_cast<float*>(ws);
    const auto* ckb = static_cast<const unsigned char*>(cache_k);
    const auto* cvb = static_cast<const unsigned char*>(cache_v);
    const Mask8 tm = pack_masks(p.tree_mask);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(cache_k) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(cache_v) & 15u) == 0u);

    const int g = p.query_heads / p.kv_heads;
    const int total_q = p.batch * g;
    const auto arch = g4::gpu::query_gpu_arch(-1).wmma_arch;

    if (p.batch >= 2 && total_q <= 16 && aligned16 && k_fmt == v_fmt && k_fmt != KvFormat::f32 &&
        arch != g4::gpu_arch::WmmaArch::unsupported) {
        const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(p.kv_heads), 1u);
        if (use_tree_mask) {
            launch_local_wmma_dispatch<true>(arch, k_fmt, grid, q, ckb, cvb, d_positions, dst, p, splits, tm, stream);
        } else {
            launch_local_wmma_dispatch<false>(arch, k_fmt, grid, q, ckb, cvb, d_positions, dst, p, splits, tm, stream);
        }
    } else {
        if (use_tree_mask) {
            launch_local_wave_dispatch<true>(k_fmt, v_fmt, aligned16, q, ckb, cvb, d_positions, dst, p, splits, tm, stream);
        } else {
            launch_local_wave_dispatch<false>(k_fmt, v_fmt, aligned16, q, ckb, cvb, d_positions, dst, p, splits, tm, stream);
        }
    }

    if (splits > 1) {
        hipLaunchKernelGGL(merge_attn_splits_26b_kernel<256>,
                           dim3(4u, static_cast<unsigned>(p.query_heads), static_cast<unsigned>(p.batch)),
                           dim3(64), 0, stream, dst, out, p.query_heads, splits);
    }
    check_hip(hipGetLastError());
}

void verify_attn_global_26b(const float* q, const void* cache_k, const void* cache_v,
                            KvFormat k_fmt, KvFormat v_fmt, const uint32_t* d_positions,
                            float* out, void* ws, size_t ws_bytes, const Attn26BParams& p,
                            hipStream_t stream) {
    require(q && cache_k && cache_v && d_positions && out, "verify_attn_global_26b: null pointer");
    require(p.batch >= 1 && p.batch <= kMaxVerifyBatch26B, "verify_attn_global_26b: batch must be in 1..8");
    require(p.head_dim == 512, "verify_attn_global_26b: head_dim must be 512");
    require(p.kv_heads > 0 && p.query_heads > 0 && (p.query_heads % p.kv_heads) == 0 &&
            (p.query_heads / p.kv_heads) <= 8,
            "verify_attn_global_26b: invalid head geometry (expected 1 <= G <= 8)");
    require(p.page_table != nullptr || p.capacity > 0u,
            "verify_attn_global_26b: linear mode requires capacity > 0");
    require(!p.ring, "verify_attn_global_26b: global attention requires ring==false");

    const bool use_tree_mask = (p.d_tree_mask != nullptr) || has_any_host_tree_mask(p);
    if (use_tree_mask) {
        require(!p.exclusive_kv_end, "verify_attn_global_26b: tree_mask requires !exclusive_kv_end");
    }

    const int splits = verify_attn_26b_splits(p);
    const size_t need = verify_attn_26b_ws_bytes(p);
    if (splits > 1) {
        require(ws != nullptr && ws_bytes >= need, "verify_attn_global_26b: workspace too small");
    }

    float* dst = (splits == 1) ? out : static_cast<float*>(ws);
    const auto* ckb = static_cast<const unsigned char*>(cache_k);
    const auto* cvb = static_cast<const unsigned char*>(cache_v);
    const Mask8 tm = pack_masks(p.tree_mask);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(cache_k) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(cache_v) & 15u) == 0u);

    const int g = p.query_heads / p.kv_heads;
    const int total_q = p.batch * g;
    const auto arch = g4::gpu::query_gpu_arch(-1).wmma_arch;

    if (p.batch >= 2 && total_q <= 64 && aligned16 && k_fmt == v_fmt && k_fmt != KvFormat::f32 &&
        arch != g4::gpu_arch::WmmaArch::unsupported) {
        const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(p.kv_heads), 1u);
        if (total_q <= 32) {
            if (use_tree_mask) {
                launch_global_wmma_dispatch<true, 32>(arch, k_fmt, grid, q, ckb, cvb, d_positions, dst, p, splits, tm, stream);
            } else {
                launch_global_wmma_dispatch<false, 32>(arch, k_fmt, grid, q, ckb, cvb, d_positions, dst, p, splits, tm, stream);
            }
        } else {
            if (use_tree_mask) {
                launch_global_wmma_dispatch<true, 64>(arch, k_fmt, grid, q, ckb, cvb, d_positions, dst, p, splits, tm, stream);
            } else {
                launch_global_wmma_dispatch<false, 64>(arch, k_fmt, grid, q, ckb, cvb, d_positions, dst, p, splits, tm, stream);
            }
        }
    } else {
        if (use_tree_mask) {
            launch_global_wave_dispatch<true>(k_fmt, v_fmt, aligned16, q, ckb, cvb, d_positions, dst, p, splits, tm, stream);
        } else {
            launch_global_wave_dispatch<false>(k_fmt, v_fmt, aligned16, q, ckb, cvb, d_positions, dst, p, splits, tm, stream);
        }
    }

    if (splits > 1) {
        hipLaunchKernelGGL(merge_attn_splits_26b_kernel<512>,
                           dim3(4u, static_cast<unsigned>(p.query_heads), static_cast<unsigned>(p.batch)),
                           dim3(64), 0, stream, dst, out, p.query_heads, splits);
    }
    check_hip(hipGetLastError());
}

void embed_concat_26b(const void* target_embd_q4, const uint32_t* d_tok, const float* d_h_in,
                      float* d_xh, int batch, int target_hidden, float emb_scale,
                      hipStream_t stream) {
    require(target_embd_q4 && d_tok && d_h_in && d_xh, "embed_concat_26b: null pointer");
    require(batch > 0 && target_hidden > 0 && (target_hidden % 32) == 0, "embed_concat_26b: invalid shape");
    require(std::isfinite(emb_scale), "embed_concat_26b: non-finite emb_scale");

    hipLaunchKernelGGL(embed_concat_26b_kernel, dim3(static_cast<unsigned>(batch)), dim3(256), 0, stream,
                       static_cast<const unsigned char*>(target_embd_q4), d_tok, d_h_in, d_xh,
                       target_hidden, emb_scale);
    check_hip(hipGetLastError());
}

void q_norm_rope_mtp_26b(float* q, const float* w_q_norm, const float* rope_freqs,
                         const uint32_t* d_pos0, int batch, int query_heads, int head_dim,
                         float eps, double rope_base, hipStream_t stream) {
    require(q && d_pos0, "q_norm_rope_mtp_26b: null pointer");
    require(batch > 0 && query_heads > 0 && (head_dim == 256 || head_dim == 512),
            "q_norm_rope_mtp_26b: invalid shape");
    require(std::isfinite(eps) && eps > 0.0f && std::isfinite(rope_base) && rope_base > 0.0,
            "q_norm_rope_mtp_26b: invalid eps or rope_base");

    const int rope_mode = classify_rope_mode(rope_base, head_dim);
    const double neg_2_over_dim_log_base = (-2.0 / double(head_dim)) * std::log(rope_base);
    const dim3 grid(static_cast<unsigned>(batch), static_cast<unsigned>((query_heads + 3) / 4));
    hipLaunchKernelGGL(q_norm_rope_mtp_26b_kernel, grid, dim3(128), 0, stream,
                       q, w_q_norm, rope_freqs, d_pos0, query_heads, head_dim, eps,
                       rope_mode, neg_2_over_dim_log_base);
    check_hip(hipGetLastError());
}

void rms_norm_26b(const float* x, const float* w, float* out, _Float16* out_fp16,
                  int batch, int cols, float eps, hipStream_t stream) {
    require(x && (out || out_fp16), "rms_norm_26b: null pointer");
    require(batch > 0 && cols > 0 && std::isfinite(eps) && eps > 0.0f, "rms_norm_26b: invalid args");

    const dim3 grid(static_cast<unsigned>(batch));
    if (cols == 2816) {
        if (out_fp16) {
            hipLaunchKernelGGL((rms_norm_26b_fixed_kernel<2816, true>), grid, dim3(256), 0, stream,
                               x, w, out, out_fp16, cols, eps);
        } else {
            hipLaunchKernelGGL((rms_norm_26b_fixed_kernel<2816, false>), grid, dim3(256), 0, stream,
                               x, w, out, out_fp16, cols, eps);
        }
    } else if (cols == 1024) {
        if (out_fp16) {
            hipLaunchKernelGGL((rms_norm_26b_fixed_kernel<1024, true>), grid, dim3(256), 0, stream,
                               x, w, out, out_fp16, cols, eps);
        } else {
            hipLaunchKernelGGL((rms_norm_26b_fixed_kernel<1024, false>), grid, dim3(256), 0, stream,
                               x, w, out, out_fp16, cols, eps);
        }
    } else {
        hipLaunchKernelGGL(rms_norm_26b_generic_kernel, grid, dim3(256), 0, stream,
                           x, w, out, out_fp16, cols, eps);
    }
    check_hip(hipGetLastError());
}

void post_attn_norm_mtp_26b(const float* att_proj, const float* w_post_attn, const float* res_in,
                            const float* w_ffn_norm, float* res_out, float* ffn_in,
                            int batch, int cols, float eps, hipStream_t stream) {
    require(att_proj && res_in && res_out && ffn_in, "post_attn_norm_mtp_26b: null pointer");
    require(res_out != ffn_in, "post_attn_norm_mtp_26b: res_out and ffn_in must be disjoint");
    require(batch > 0 && cols > 0 && std::isfinite(eps) && eps > 0.0f, "post_attn_norm_mtp_26b: invalid args");

    const dim3 grid(static_cast<unsigned>(batch));
    if (cols == 1024) {
        hipLaunchKernelGGL(post_attn_norm_mtp_26b_fixed_kernel<1024>, grid, dim3(256), 0, stream,
                           att_proj, w_post_attn, res_in, w_ffn_norm, res_out, ffn_in, cols, eps);
    } else if (cols == 2816) {
        hipLaunchKernelGGL(post_attn_norm_mtp_26b_fixed_kernel<2816>, grid, dim3(256), 0, stream,
                           att_proj, w_post_attn, res_in, w_ffn_norm, res_out, ffn_in, cols, eps);
    } else {
        hipLaunchKernelGGL(post_attn_norm_mtp_26b_generic_kernel, grid, dim3(256), 0, stream,
                           att_proj, w_post_attn, res_in, w_ffn_norm, res_out, ffn_in, cols, eps);
    }
    check_hip(hipGetLastError());
}

void ffn_finish_mtp_26b(const float* ffn_raw, const float* w_post_ffw, const float* res_in,
                        const float* w_layer_scale, const float* w_next_norm,
                        float* res_out, float* next_norm_out, int batch, int cols, float eps,
                        hipStream_t stream) {
    require(ffn_raw && res_in && res_out, "ffn_finish_mtp_26b: null pointer");
    require(!next_norm_out || next_norm_out != res_out, "ffn_finish_mtp_26b: next_norm_out must be disjoint from res_out");
    require(batch > 0 && cols > 0 && std::isfinite(eps) && eps > 0.0f, "ffn_finish_mtp_26b: invalid args");

    const dim3 grid(static_cast<unsigned>(batch));
    if (cols == 1024) {
        hipLaunchKernelGGL(ffn_finish_mtp_26b_fixed_kernel<1024>, grid, dim3(256), 0, stream,
                           ffn_raw, w_post_ffw, res_in, w_layer_scale, w_next_norm,
                           res_out, next_norm_out, cols, eps);
    } else if (cols == 2816) {
        hipLaunchKernelGGL(ffn_finish_mtp_26b_fixed_kernel<2816>, grid, dim3(256), 0, stream,
                           ffn_raw, w_post_ffw, res_in, w_layer_scale, w_next_norm,
                           res_out, next_norm_out, cols, eps);
    } else {
        hipLaunchKernelGGL(ffn_finish_mtp_26b_generic_kernel, grid, dim3(256), 0, stream,
                           ffn_raw, w_post_ffw, res_in, w_layer_scale, w_next_norm,
                           res_out, next_norm_out, cols, eps);
    }
    check_hip(hipGetLastError());
}

void post_attn_norm_three_verify_26b(const float* att_proj, const float* res_in,
                                     const float* w_post_attn, const float* w_ffn_norm,
                                     const float* w_pre_ffw2, const float* w_router_scale,
                                     float* res_out, float* dense_in, _Float16* dense_in_fp16,
                                     float* moe_in, float* router_in,
                                     int batch, int cols, float eps, float router_scalar,
                                     hipStream_t stream) {
    require(att_proj && res_in && w_post_attn && w_ffn_norm && w_pre_ffw2 && w_router_scale &&
            res_out && dense_in && moe_in && router_in,
            "post_attn_norm_three_verify_26b: null pointer");
    require(res_out != dense_in && res_out != moe_in && res_out != router_in &&
            dense_in != moe_in && dense_in != router_in && moe_in != router_in,
            "post_attn_norm_three_verify_26b: outputs must be pairwise disjoint");
    require(batch > 0 && cols > 0 && std::isfinite(eps) && eps > 0.0f && std::isfinite(router_scalar),
            "post_attn_norm_three_verify_26b: invalid args");

    const dim3 grid(static_cast<unsigned>(batch));
    if (cols == 2816) {
        if (dense_in_fp16) {
            hipLaunchKernelGGL(post_attn_norm_three_2816_kernel<true>, grid, dim3(256), 0, stream,
                               att_proj, res_in, w_post_attn, w_ffn_norm, w_pre_ffw2, w_router_scale,
                               res_out, dense_in, dense_in_fp16, moe_in, router_in, cols, eps, router_scalar);
        } else {
            hipLaunchKernelGGL(post_attn_norm_three_2816_kernel<false>, grid, dim3(256), 0, stream,
                               att_proj, res_in, w_post_attn, w_ffn_norm, w_pre_ffw2, w_router_scale,
                               res_out, dense_in, dense_in_fp16, moe_in, router_in, cols, eps, router_scalar);
        }
    } else {
        hipLaunchKernelGGL(post_attn_norm_three_generic_kernel, grid, dim3(256), 0, stream,
                           att_proj, res_in, w_post_attn, w_ffn_norm, w_pre_ffw2, w_router_scale,
                           res_out, dense_in, dense_in_fp16, moe_in, router_in, cols, eps, router_scalar);
    }
    check_hip(hipGetLastError());
}

void moe_reduce_ffn_finish_verify_26b(const float* exdown_scaled, const float* route_weights,
                                      const float* dense_raw, const float* res_in,
                                      const float* w_post1, const float* w_post2,
                                      const float* w_post_ffw, const float* w_layer_scale,
                                      const float* w_next_norm, float* res_out,
                                      float* next_norm_out, _Float16* next_norm_fp16,
                                      int batch, int top_k, int cols, float eps,
                                      hipStream_t stream) {
    require(exdown_scaled && route_weights && dense_raw && res_in &&
            w_post1 && w_post2 && w_post_ffw && res_out,
            "moe_reduce_ffn_finish_verify_26b: null pointer");
    require(!next_norm_out || next_norm_out != res_out,
            "moe_reduce_ffn_finish_verify_26b: next_norm_out must be disjoint from res_out");
    require(batch > 0 && top_k > 0 && cols > 0 && std::isfinite(eps) && eps > 0.0f,
            "moe_reduce_ffn_finish_verify_26b: invalid args");

    const dim3 grid(static_cast<unsigned>(batch));
    const bool has_next = (w_next_norm != nullptr && next_norm_out != nullptr);
    if (cols == 2816) {
        if (has_next && next_norm_fp16) {
            hipLaunchKernelGGL((moe_reduce_ffn_finish_2816_kernel<true, true>), grid, dim3(256), 0, stream,
                               exdown_scaled, route_weights, dense_raw, res_in,
                               w_post1, w_post2, w_post_ffw, w_layer_scale, w_next_norm,
                               res_out, next_norm_out, next_norm_fp16, top_k, cols, eps);
        } else if (has_next) {
            hipLaunchKernelGGL((moe_reduce_ffn_finish_2816_kernel<true, false>), grid, dim3(256), 0, stream,
                               exdown_scaled, route_weights, dense_raw, res_in,
                               w_post1, w_post2, w_post_ffw, w_layer_scale, w_next_norm,
                               res_out, next_norm_out, next_norm_fp16, top_k, cols, eps);
        } else if (next_norm_fp16) {
            hipLaunchKernelGGL((moe_reduce_ffn_finish_2816_kernel<false, true>), grid, dim3(256), 0, stream,
                               exdown_scaled, route_weights, dense_raw, res_in,
                               w_post1, w_post2, w_post_ffw, w_layer_scale, w_next_norm,
                               res_out, next_norm_out, next_norm_fp16, top_k, cols, eps);
        } else {
            hipLaunchKernelGGL((moe_reduce_ffn_finish_2816_kernel<false, false>), grid, dim3(256), 0, stream,
                               exdown_scaled, route_weights, dense_raw, res_in,
                               w_post1, w_post2, w_post_ffw, w_layer_scale, w_next_norm,
                               res_out, next_norm_out, next_norm_fp16, top_k, cols, eps);
        }
    } else {
        hipLaunchKernelGGL(moe_reduce_ffn_finish_generic_kernel, grid, dim3(256), 0, stream,
                           exdown_scaled, route_weights, dense_raw, res_in,
                           w_post1, w_post2, w_post_ffw, w_layer_scale, w_next_norm,
                           res_out, next_norm_out, next_norm_fp16, top_k, cols, eps);
    }
    check_hip(hipGetLastError());
}

void compact_kv_slots_26b(void* const* layer_k, void* const* layer_v,
                          const uint8_t* layer_is_global, int num_layers,
                          KvFormat k_fmt, KvFormat v_fmt,
                          uint32_t local_cap, uint32_t global_cap,
                          const int32_t* page_table, uint32_t page_table_stride, uint32_t session,
                          uint32_t pos0, const uint32_t* src_offsets, const uint32_t* dst_offsets,
                          int num_moves, hipStream_t stream) {
    require(num_moves >= 0 && num_moves <= 7, "compact_kv_slots_26b: num_moves must be in 0..7");
    if (num_moves == 0 || num_layers == 0) return;
    require(layer_k && layer_v && layer_is_global && src_offsets && dst_offsets,
            "compact_kv_slots_26b: null pointer");
    require(num_layers > 0, "compact_kv_slots_26b: num_layers must be > 0");

    CompactMoves7 mv{};
    mv.count = num_moves;
    for (int m = 0; m < num_moves; ++m) {
        mv.src_off[m] = src_offsets[m];
        mv.dst_off[m] = dst_offsets[m];
    }

    const size_t loc_k_b = kv_token_bytes(k_fmt, 8u, 256u);
    const size_t loc_v_b = kv_token_bytes(v_fmt, 8u, 256u);
    const size_t glob_k_b = kv_token_bytes(k_fmt, 2u, 512u);
    const size_t glob_v_b = kv_token_bytes(v_fmt, 2u, 512u);

    for (int off = 0; off < num_layers; off += 32) {
        CompactLayersChunk chunk{};
        chunk.count = std::min(32, num_layers - off);
        for (int i = 0; i < chunk.count; ++i) {
            chunk.k[i] = layer_k[off + i];
            chunk.v[i] = layer_v[off + i];
            chunk.is_global[i] = layer_is_global[off + i];
            if (chunk.is_global[i] == 0u) {
                require(local_cap > 0u, "compact_kv_slots_26b: local_cap must be > 0 for local layers");
            } else if (!page_table) {
                require(global_cap > 0u, "compact_kv_slots_26b: global_cap must be > 0 for linear global layers");
            }
        }
        hipLaunchKernelGGL(compact_kv_slots_26b_kernel,
                           dim3(static_cast<unsigned>(chunk.count * 2)), dim3(256), 0, stream,
                           chunk, mv, loc_k_b, loc_v_b, glob_k_b, glob_v_b,
                           local_cap, global_cap, page_table, page_table_stride, session, pos0);
        check_hip(hipGetLastError());
    }
}

void mtp_spine_tree8_init_26b(SpineTree8State26B* st, const void* d_top2_d0,
                              uint32_t root_tok, uint32_t pos0, float branch_min_prob,
                              const float* d_h_d0, float* d_h_next_pair, int target_hidden,
                              hipStream_t stream) {
    require(st && d_top2_d0, "mtp_spine_tree8_init_26b: null pointer");
    require(target_hidden >= 0, "mtp_spine_tree8_init_26b: target_hidden must be >= 0");
    hipLaunchKernelGGL(mtp_spine_tree8_init_26b_kernel, dim3(1), dim3(256), 0, stream,
                       st, static_cast<const Top2Prob26BInternal*>(d_top2_d0),
                       root_tok, pos0, branch_min_prob, d_h_d0, d_h_next_pair, target_hidden);
    check_hip(hipGetLastError());
}

void mtp_spine_tree8_step_26b(SpineTree8State26B* st, const void* d_top2,
                              int depth, bool final_depth,
                              const float* d_h_out_pair, float* d_h_next_pair, int target_hidden,
                              hipStream_t stream) {
    require(st && d_top2, "mtp_spine_tree8_step_26b: null pointer");
    require(depth >= 1 && depth <= 7, "mtp_spine_tree8_step_26b: depth must be in 1..7");
    require(target_hidden >= 0, "mtp_spine_tree8_step_26b: target_hidden must be >= 0");
    hipLaunchKernelGGL(mtp_spine_tree8_step_26b_kernel, dim3(1), dim3(256), 0, stream,
                       st, static_cast<const Top2Prob26BInternal*>(d_top2),
                       depth, final_depth, d_h_out_pair, d_h_next_pair, target_hidden);
    check_hip(hipGetLastError());
}

} // namespace g4::gpu::m26b
