# How this part relates to the other seven

## Where it sits

```
Member 2 (preprocessing)  ->  Member 1 (training)  ->  [ THIS REPOSITORY ]
                                                          explains the result
                                                                 |
                                                                 v
                                            Member 6 (backend) serves it
```

## What it depends on

Nothing to run. Conceptually it depends on Member 1 having produced the
checkpoint you describe.

## What depends on it

- **Member 6 (backend)** loads this architecture in `app.py`. The construction
  there is `efficientnet_b0(weights=None)` plus a `Linear(1280, 18)` head — the
  same two lines as the training script, without the download.
- **Member 5 (evaluation)** reports the numbers this architecture produces.
- **Member 8 (integration)** tests the model through the API.

## Boundaries

- **With Member 1.** Member 1 chose the hyper-parameters and ran the training. If
  you are asked "why this learning rate", the honest answer is "Member 1 set it
  and here is the schedule" — do not invent a rationale.
- **With Member 4.** You own the *brand* architecture (EfficientNet). Member 4
  owns the *price* architecture (`CarPriceNet`). They are two different models in
  the same application.
- **With Member 5.** You explain how the model works. They explain how well it
  works and where it fails.
