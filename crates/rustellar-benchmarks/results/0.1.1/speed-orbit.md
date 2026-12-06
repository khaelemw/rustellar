## rustellar-orbit speed

| Mean anomalies | e | rustellar-orbit | exoplanet-core 0.4.0 | PyTransit 2.6.18 |
|--:|--:|--:|--:|--:|
| 100 | 0.1 | 84 ns | 158 ns | 149 ns |
| 100 | 0.5 | 81 ns | 160 ns | 170 ns |
| 100 | 0.9 | 82 ns | 160 ns | 202 ns |
| 100 | 0.999 | 83 ns | 164 ns | 219 ns |
| 1000000 | 0.1 | 48 ns | 58 ns | 80 ns |
| 1000000 | 0.5 | 48 ns | 57 ns | 107 ns |
| 1000000 | 0.9 | 50 ns | 59 ns | 124 ns |
| 1000000 | 0.999 | 52 ns | 58 ns | 409 ns |

| Case | rustellar-orbit | scipy 1.17.1 + exoplanet-core 0.4.0 |
|---|--:|--:|
| single | 0.16 ms | 4.04 ms |
| eccentric | 1.39 ms | 20.37 ms |
| near circular | 0.10 ms | 3.90 ms |
| high e | 1.12 ms | 12.66 ms |
| two planets trend | 0.89 ms | 17.47 ms |
| jitter | 1.91 ms | 171.08 ms |
| sparse jitter | 0.35 ms | 38.77 ms |

| Case | rustellar-orbit | thejoker 1.3.1 |
|---|--:|--:|
| single | 1653 ns | 6836 ns |
| trend | 1982 ns | 14075 ns |

| Case | rustellar-orbit | numpy 2.4.3 | rustellar-orbit, background | htof 1.2.1, background |
|---|--:|--:|--:|--:|
| positions | 10310 ns | 77561 ns | 7.4 µs | 308.0 µs |
| along_scan | 12884 ns | 81208 ns | - | - |
| faint | 33385 ns | 99300 ns | 17.0 µs | 651.1 µs |

(16 s)

