"""Screenshot -> layout.

    geometry   map corners <-> tiles, rectification, upright crops
    grid       find the map grid in a screenshot automatically
    exemplar   parse by matching sprite crops cut from a few labelled screenshots
    model      a small learned detector (trained on labelled or synthetic images)
    dataset    label files -> training examples, with augmentation
    synth      synthetic screenshots, only for testing the plumbing
    metrics    precision / recall / exact-layout scores
    overlay    review pictures: grid and layout drawn over the screenshot
"""
