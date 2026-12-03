## Dependencies

Install base environment:

- Python 3.9
- PyTorch == 2.4.0
- torchvision == 0.19.0
- numpy
- timm == 0.4.12


## Data preparation

The ImageNet dataset should be prepared as follows:

```
$ tree data
imagenet
├── train
│   ├── class1
│   │   ├── img1.jpeg
│   │   ├── img2.jpeg
│   │   └── ...
│   ├── class2
│   │   ├── img3.jpeg
│   │   └── ...
│   └── ...
└── val
    ├── class1
    │   ├── img4.jpeg
    │   ├── img5.jpeg
    │   └── ...
    ├── class2
    │   ├── img6.jpeg
    │   └── ...
    └── ...
```

## Train Models from Scratch

To train our model on ImageNet from scratch, see pretrain.sh and run:

```shell
bash pretrain.sh
```
