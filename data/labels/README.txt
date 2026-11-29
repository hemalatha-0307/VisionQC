Printed-label defect dataset (2 products)

herbal_tea/  and  organic_honey/  each contain:
  reference.png         clean golden label (the "reference")
  test_01..20.jpg       test photos -> use these for building and tuning
  test_XX.txt           answer file: one defect per line "x1 y1 x2 y2 type"
                        (same space-separated format as the Arduino set; empty file = good label, should PASS)
  unseen/test_01..20    a second set made with a different random seed
                        -> FINAL accuracy check only, never tune on it
  preview.jpg           reference + first tests with answer boxes drawn

annotations.csv = every box in one table (product, set, image, box, type, ink)

Photos look like hand-held phone shots: small tilt/perspective, rotation up to 5 deg,
shift, scale, uneven lighting, exposure change (kept below clipping), slight blur, noise, JPEG.
v2 (fixed): no over-exposed photos any more, and smudge boxes are now tight around the visible smear.

Defect types:
  missing ink: missing_text, scratch, torn_corner, faded_print
  extra ink  : smudge, stain

Counts: test set   43 defects + 10 good labels
        unseen set 39 defects + 10 good labels
Each type appears 6-8 times per set (balanced).

Regenerate: python generate_labels.py
