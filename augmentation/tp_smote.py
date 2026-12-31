"""
augmentation/tp_smote.py

TP-SMOTE (Type-Preserving SMOTE), the oversampler proposed in the paper.

This is a thin, named entry point to BoundaryStabilizedSMOTEv2 (earlier internal name: BS-SMOTE)
with the final settings: no percentile clipping. Experiment scripts call the same generator
through the key 'bs_final_noclip' in experiments/common.py.

Generation rule per synthetic sample (one seed sample x_i, one of its k nearest minority neighbours x_nn,
one lambda ~ U(0,1) shared by all variables of that sample):
  continuous : x_i + lambda * (x_nn - x_i)                       (linear interpolation)
  binary     : x_nn with probability lambda, else x_i            (independent draw per variable)
  ordinal    : same rule as binary, so only observed levels are produced
  group      : a one-hot block (e.g. body position) is copied as a whole from x_nn (prob. lambda) or x_i
Neighbours are found among minority samples with Euclidean distance on the raw scale.
The minority class is oversampled to 1:1.
"""
from augmentation.bs_smote_v2 import BoundaryStabilizedSMOTEv2


class TPSMOTE(BoundaryStabilizedSMOTEv2):
    def __init__(self, k_neighbors=5, feature_type_map=None, onehot_groups=None, random_state=42):
        """feature_type_map : {column index: 'continuous' | 'binary' | 'ordinal' | 'group'}
        onehot_groups    : [[col, col, ...], ...] columns that form one one-hot encoded nominal variable"""
        super().__init__(k_neighbors=k_neighbors, feature_type_map=feature_type_map,
                         onehot_groups=onehot_groups, clip=False, random_state=random_state)
