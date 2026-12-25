# VERBATIM EXCERPT — do not edit.
# Source: src/training/train_brand.py, lines 434-518 of the CarVision project.
# This is the only place in the project where the brand architecture is constructed
# and where the fine-tuning schedule is defined. It is reproduced here so this
# repository is self-contained; the authoritative copy lives in Member 1's repository.
#
# What it shows, in order:
#   1. the ImageNet-pretrained EfficientNet-B0 is loaded
#   2. its 1000-class head is replaced with an 18-class head
#   3. the backbone is frozen and the head alone is trained
#   4. after 2 epochs the backbone is unfrozen with differential learning rates

    # -----------------------------------------------------

    print("\nLoading pretrained EfficientNet-B0...")

    weights = models.EfficientNet_B0_Weights.DEFAULT

    model = models.efficientnet_b0(weights=weights)

    input_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        input_features,
        num_classes
    )

    model = model.to(DEVICE)

    # -----------------------------------------------------
    # FREEZE BACKBONE INITIALLY
    # -----------------------------------------------------

    for parameter in model.features.parameters():
        parameter.requires_grad = False

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=0.001,
        weight_decay=0.0001
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=DEVICE.type == "cuda"
    )

    scheduler = None

    # -----------------------------------------------------
    # TRAINING
    # -----------------------------------------------------

    best_car_accuracy = -1
    best_macro_f1 = -1
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    print("\nStarting training...")

    for epoch in range(1, EPOCHS + 1):

        start_time = time.time()

        # Unfreeze complete model after head warm-up.
        if epoch == HEAD_ONLY_EPOCHS + 1:

            print("\nUnfreezing complete EfficientNet backbone...")

            for parameter in model.features.parameters():
                parameter.requires_grad = True

            optimizer = torch.optim.AdamW(
                [
                    {
                        "params": model.features.parameters(),
                        "lr": 0.0001
                    },
                    {
                        "params": model.classifier.parameters(),
                        "lr": 0.0005
                    }
                ],
                weight_decay=0.0001
            )

            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="max",
                factor=0.5,
                patience=2
            )

