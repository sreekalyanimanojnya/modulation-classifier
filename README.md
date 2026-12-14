# Modulation Classifier

Automatic modulation classification (AMC) of **BPSK, QPSK, 8PSK, 16-QAM and 64-QAM** signals over an AWGN channel, using **higher-order cumulants** and a Random Forest. A classic communications-engineering problem used in cognitive radio and spectrum monitoring.

![accuracy](docs/accuracy_vs_snr.png)

## Idea
Each modulation has a distinct constellation, so the 2nd and 4th-order statistics of the received samples differ. Cumulants are a good choice because they stay informative under noise and their magnitudes do not change with an unknown carrier phase. The pipeline:
1. Generate unit-power symbols for each modulation, apply a random carrier phase, and add AWGN at a chosen SNR.
2. Extract phase-invariant features: |C20|, |C40|, |C41|, C42 (all normalised by C21), kurtosis, and amplitude spread.
3. Train a Random Forest on frames across -10 to 20 dB SNR, and test on frames it has never seen.

## Sanity check against theory
With no noise, the measured cumulants match the known theoretical values:

| Modulation | measured \|C40\|/C21² | measured C42/C21² |
|---|---|---|
| BPSK | 2.000 | -2.000 |
| QPSK | 1.000 | -1.000 |
| 8PSK | 0.000 | -1.000 |
| 16QAM | 0.683 | -0.681 |
| 64QAM | 0.620 | -0.617 |

## Results (simulation, 1024 symbols per frame)
| SNR | -10 dB | 0 dB | 10 dB | 14 dB | 16 dB | 20 dB |
|---|---|---|---|---|---|---|
| Accuracy | 31.6% | 53.4% | 78.0% | 94.6% | 97.2% | 95.2% |

![confusion](docs/confusion_matrix_10dB.png)

**What the results show:**
- BPSK, QPSK and 8PSK are separated perfectly at 10 dB.
- Nearly all remaining errors are **16-QAM vs 64-QAM**. Their 4th-order cumulants are very close (0.683 vs 0.620), and noise blurs the difference. Accuracy rises above 94% once SNR reaches about 14 dB.
- The random-guess baseline is 20%.

![constellations](docs/constellations.png)

## Run it
```bash
pip install -r requirements.txt
cd src
python run_experiment.py
```
It prints the theory check and the accuracy at each SNR, and saves the plots to `docs/`. It takes about 10 seconds.

## Limitations and next steps
- This is a **simulation**: ideal AWGN, perfect symbol timing, and no frequency offset, fading, or pulse shaping.
- Add **6th-order cumulants** or an amplitude-histogram feature to separate 16-QAM from 64-QAM at lower SNR.
- Try a small CNN on raw I/Q samples and compare it with the cumulant approach.
- Test on a public dataset such as RadioML, and with real SDR captures.

## Structure
```
src/modclass.py        signal generation, cumulant features
src/run_experiment.py  theory check, training, plots
docs/                  figures and results
```
