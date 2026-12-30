# Dataset

Human Activity Recognition Using Smartphones, Anguita et al. (2013).
UCI Machine Learning Repository, https://doi.org/10.24432/C54S4K.
Source: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
Dataset license: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

The original 561 feature positions are retained. Repeated feature names have
distinct positional identifiers in the API schema. The subject identifier
is used only for evaluation splits and descriptive metrics. The activity is
the target. The data preparation script converts the official numeric
feature tables into CSVs without feature recomputation or label changes.

The course CSVs were verified against the official archive: ordered feature
names, each feature value, activity labels and subject IDs match exactly in
both partitions. Official archive SHA-256:
`c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031`.

Raw inertial signal windows are available in the official archive. The
current model consumes extracted vectors, not arbitrary raw signals. Any
replay interface must use aligned source windows and distinguish replay
from live inference.

The bundled demo samples and prediction CSVs are derived from the same UCI
source and retain its CC BY 4.0 attribution. Demo windows are selected subsets;
prediction tables contain model-generated labels alongside official labels.

The source README specifies acceleration in standard gravity units (g) and
angular velocity in radians per second. The inertial windows are preprocessed
signals rather than the normalized extracted feature vectors.
