# Results Interpretation Template

## Direct baseline

Experiment 1 used the original KSDD2 images, BCE loss and no special augmentation. It produced an Average Precision of **[AP]**, defective-image Dice of **[Dice]**, IoU of **[IoU]**, image recall of **[Recall]** and false-negative rate of **[FNR]**.

## Imbalance handling

Compared with Experiment 1, Experiment 2 changed **[metrics]** by **[values]**. Because balanced sampling and BCE/Dice were introduced together, this difference is attributed to the combined imbalance-handling package rather than either component individually.

## CLAHE

Compared with Experiment 2, CLAHE **[improved/did not improve]** the localization of faint defects. Dice changed from **[value]** to **[value]**, while image precision changed from **[value]** to **[value]**. The qualitative examples suggest that CLAHE **[revealed faint boundaries/amplified harmless texture]**.

## Standard augmentation

Compared with Experiment 2, standard augmentation **[improved/did not improve]** generalization. The main changes were **[metrics and values]**.

## Mask-guided Copy-Paste

Compared with Experiment 4, Copy-Paste changed recall from **[value]** to **[value]**, FNR from **[value]** to **[value]**, Dice from **[value]** to **[value]** and IoU from **[value]** to **[value]**. Visual inspection showed **[realistic/helpful or artificial/problematic]** pasted samples.

## Final conclusion

The most effective controlled configuration was **[experiment]**. The findings **[support/do not support/partially support]** the hypothesis that domain-specific image processing and mask-guided composition can improve a fixed segmentation model without using a heavy generative architecture.

