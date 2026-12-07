# Data sources and attribution

The ECG waveforms and beat annotations included in this project are derived from the **MIT-BIH Arrhythmia Database, version 1.0.0**, hosted by PhysioNet.

- Database: https://physionet.org/content/mitdb/1.0.0/
- DOI: https://doi.org/10.13026/C2F305
- Data license: Open Data Commons Attribution License v1.0 (ODC-By 1.0), https://opendatacommons.org/licenses/by/1-0/
- Database attribution: Moody, G. B., & Mark, R. G. (2005). *MIT-BIH Arrhythmia Database* (version 1.0.0). PhysioNet.
- Associated paper: Moody, G. B., & Mark, R. G. (2001). *The Impact of the MIT-BIH Arrhythmia Database*. IEEE Engineering in Medicine and Biology Magazine, 20(3), 45–50. https://doi.org/10.1109/51.932724

Derived data in this repository include the 23 evaluation records under `D6_Week1/a9/data/`, the 1,024-beat fixture under `D6_Week1_Model/data/`, and the record 200 demo segment and generated test vectors under `D6_PYNQ_ECG/`. Signal selection, beat extraction, normalization, class mapping and train/validation/test splitting are implemented in the supplied scripts. Records 201 and 202 belong to the same subject and are both assigned to the test set.

Preserve this attribution and the applicable database license when redistributing these data or derived database contents. No code license has been selected for the team's original source code in this snapshot; the dataset license is not a blanket license for the source code, slides, or third-party tools.
