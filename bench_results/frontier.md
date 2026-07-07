# accumfrontier frontier (regenerate with tools/run_bench.sh)
#
# Reduction sum_i a[i]*b[i] over N terms, relative error vs a double oracle,
# median of 64 fixed-seed trials per cell. N = attention head_dim / hidden /
# FFN intermediate / vocab. regime = random-sign N(0,1) vs same-sign |N(0,1)|.
# inf/nan at same-sign vocab: the true sum exceeds fp16 max (65504), a range
# wall distinct from the precision wall.

N 128 regime random method fp16_naive median_relerr 1.218425e-03 min 1.209076e-06 max 1.339545e-02
N 128 regime random method fp16_pairwise median_relerr 4.202126e-04 min 1.209076e-06 max 7.543421e-03
N 128 regime random method fp16_kahan median_relerr 2.507135e-04 min 1.209076e-06 max 2.778397e-03
N 128 regime random method fp32_naive median_relerr 1.614210e-07 min 2.566545e-09 max 1.416808e-06
N 1536 regime random method fp16_naive median_relerr 4.287838e-03 min 1.920096e-05 max 7.381278e-02
N 1536 regime random method fp16_pairwise median_relerr 6.668905e-04 min 4.339853e-07 max 8.327803e-03
N 1536 regime random method fp16_kahan median_relerr 3.019133e-04 min 7.019139e-06 max 7.873731e-03
N 1536 regime random method fp32_naive median_relerr 6.002322e-07 min 2.282589e-08 max 7.380186e-06
N 8960 regime random method fp16_naive median_relerr 9.079444e-03 min 3.420783e-04 max 2.279698e-01
N 8960 regime random method fp16_pairwise median_relerr 6.689432e-04 min 4.920639e-06 max 1.711558e-02
N 8960 regime random method fp16_kahan median_relerr 3.097003e-04 min 1.354493e-06 max 8.970128e-03
N 8960 regime random method fp32_naive median_relerr 1.419683e-06 min 8.248289e-09 max 1.387169e-05
N 151936 regime random method fp16_naive median_relerr 3.372795e-02 min 3.669719e-04 max 2.187601e+00
N 151936 regime random method fp16_pairwise median_relerr 7.641460e-04 min 1.063250e-05 max 2.348751e-02
N 151936 regime random method fp16_kahan median_relerr 3.498293e-04 min 3.734395e-06 max 1.908081e-02
N 151936 regime random method fp32_naive median_relerr 6.975586e-06 min 2.892862e-08 max 1.532919e-04
N 128 regime same method fp16_naive median_relerr 7.497080e-04 min 7.015776e-08 max 4.327127e-03
N 128 regime same method fp16_pairwise median_relerr 2.780383e-04 min 7.015776e-08 max 8.566893e-04
N 128 regime same method fp16_kahan median_relerr 2.230617e-04 min 7.015776e-08 max 4.696075e-04
N 128 regime same method fp32_naive median_relerr 1.088016e-07 min 3.628368e-09 max 4.139633e-07
N 1536 regime same method fp16_naive median_relerr 1.826770e-02 min 8.017738e-03 max 3.050576e-02
N 1536 regime same method fp16_pairwise median_relerr 1.768452e-04 min 7.997380e-06 max 7.460221e-04
N 1536 regime same method fp16_kahan median_relerr 1.013906e-04 min 5.261229e-06 max 4.577797e-04
N 1536 regime same method fp32_naive median_relerr 4.066003e-07 min 8.608201e-09 max 1.393896e-06
N 8960 regime same method fp16_naive median_relerr 2.329561e-01 min 2.162075e-01 max 2.476161e-01
N 8960 regime same method fp16_pairwise median_relerr 3.053415e-04 min 1.065228e-05 max 7.777734e-04
N 8960 regime same method fp16_kahan median_relerr 1.885480e-04 min 4.236060e-06 max 3.587513e-04
N 8960 regime same method fp32_naive median_relerr 9.056424e-07 min 3.465650e-09 max 4.126145e-06
N 151936 regime same method fp16_naive median_relerr 8.469011e-01 min 8.406276e-01 max 8.515774e-01
N 151936 regime same method fp16_pairwise median_relerr inf min inf max inf
N 151936 regime same method fp16_kahan median_relerr nan min nan max nan
N 151936 regime same method fp32_naive median_relerr 8.047507e-06 min 3.344771e-07 max 2.848959e-05
