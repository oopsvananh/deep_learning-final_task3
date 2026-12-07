# Shared SNR dataset

The source images are committed in `data/raw/SNRdataset/`. After cloning
the repository (or running `git pull`), no separate download is needed.

Source: https://github.com/ejeong93/SNRdataset
Revision: `d14305098533aea882703ebdfbc003ed14a48f01`
License: MIT; the original LICENSE and README are included with the images.

| Group | Train | Test |
| --- | ---: | ---: |
| EUR | 7,232 | 1,052 |
| JPY_1K_5K | 7,680 | 1,009 |
| JPY_2K_10K | 9,566 | 1,880 |
| KRW | 9,024 | 1,910 |
| Total | 33,502 | 5,851 |

Labels are the text after the final underscore in each BMP filename,
without the extension. Preserve letter case.

`src/download_snr.py` can restore the original dataset if needed.
The downloaded ZIP and generated reports are excluded from this commit.
