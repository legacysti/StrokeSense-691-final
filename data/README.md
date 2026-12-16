# data/

| Path | What |
| --- | --- |
| `manifest_thetis.csv` | one row per THETIS clip: clip id, player (p1–p55), stroke, skill (p1–p31 beginner, p32–p55 expert), fps, frames |
| `manifest_court.csv` | one row per court clip: player (P1 pro, P2 semi-pro), stroke, condition (ball / shadow / fault), fault type, status (`good` clips are the 366 analysed) |
| `thetis_handedness.csv` | per-player mirroring decision (THETIS RGB is mirrored; see report §2.1.1) |
| `thetis_venue.csv` | THETIS recording venue per player (venue check, report §3.1) |
| `keypoints/rtmpose/thetis/*.npz` | RTMPose-m keypoints for the 1,980 THETIS clips: `kp[T, 17, 3]` = pixel x, y and confidence, COCO-17 joint order |
| `keypoints/rtmpose/court/*.npz` | the same for the 375 court clips in the manifest |
| `gold/*.csv` | the hand-labelled pose gold set (100 frames + 10 repeats) and estimator predictions |
| `coach_review_form.csv` | the author's blind coaching readings (report §3.7) |
| `contact_gold.csv`, `contact_gold_queue.csv` | the author's blind ball-contact marks (366 court + 120 THETIS clips + 49 hidden repeats) and the fixed marking order |
| `contact_review.csv`, `contact_review_queue.csv` | second look at court clips where the hand mark and the sound of the hit disagreed by more than 6 of 64 frames |
| `contact_clean.csv` | the contact frame used by the final run, built from the marks and review (`scripts/build_contact_clean.py`; hashed in `../LOCK.json`) |

Not included:
- **Raw video.** THETIS is public (https://github.com/THETIS-dataset/dataset, folder `VIDEO_RGB`, about 3.7 GB). The
  court video is withheld to protect the two players; the scripts that need it (contact labelling, notebook stills,
  demo gallery) say so when it is missing.
- **ViTPose and MediaPipe keypoints** (used only by v1's estimator-swap test, report §3.5); their results are in `../results/v1_v2/`.
- Gold-set image crops (they are video frames).
