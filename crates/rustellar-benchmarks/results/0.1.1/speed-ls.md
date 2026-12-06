## rustellar-ls speed

| Points x frequencies | exact, 1 thread | exact, 16 threads | astropy 7.2.0 slow | astropy 7.2.0 cython |
|---|--:|--:|--:|--:|
| 1,000 x 10,000 | 67 ms | 9.0 ms | 0.51 s | 0.23 s |
| 10,000 x 10,000 | 0.67 s | 92 ms | 5.4 s | 2.3 s |

The fast method on 16 threads, against astropy's (which has no tolerance):

| Points x frequencies | tolerance 1e-6 | tolerance 1e-12 | astropy 7.2.0 fast |
|---|--:|--:|--:|
| 1,000 x 10,000 | 3.0 ms | 3.1 ms | 7.7 ms |
| 10,000 x 10,000 | 3.9 ms | 4.6 ms | 9.4 ms |
| 10,000 x 100,000 | 28 ms | 29 ms | 80 ms |
| 100,000 x 100,000 | 38 ms | 41 ms | 0.12 s |
| 1,000,000 x 1,000,000 | 0.34 s | 0.37 s | 2.0 s |

The multiband periodogram, three bands, against astropy 7.2.0's flexible method (`nterms_base=1, nterms_band=0` for shared, `0, 1` for independent):

| Points per band x frequencies | Model | 1 thread | 16 threads | astropy 7.2.0 |
|---|---|--:|--:|--:|
| 3 x 100 x 10,000 | shared | 21 ms | 4.1 ms | 0.53 s |
| 3 x 100 x 10,000 | independent | 22 ms | 4.0 ms | 0.79 s |
| 3 x 1,000 x 10,000 | shared | 0.20 s | 28 ms | 1.3 s |
| 3 x 1,000 x 10,000 | independent | 0.21 s | 26 ms | 2.3 s |

The multiband fast method on 16 threads, three bands, against astropy 7.2.0's multiband fast method (`sb_method="fast"`: each band's fast periodogram, combined; independent sinusoids only, and weighted by the sum of each band's squared powers, not its chi-squared, so not the same power):

| Points per band x frequencies | Model | tolerance 1e-6 | tolerance 1e-12 | astropy 7.2.0 |
|---|---|--:|--:|--:|
| 3 x 1,000 x 100,000 | shared | 72 ms | 74 ms | 0.22 s |
| 3 x 1,000 x 100,000 | independent | 82 ms | 83 ms | 0.22 s |
| 3 x 100,000 x 1,000,000 | shared | 0.69 s | 0.69 s | 4.3 s |
| 3 x 100,000 x 1,000,000 | independent | 0.74 s | 0.75 s | 4.3 s |

(22 s)

