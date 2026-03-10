# IEEE-CIS Fraud Detection Dataset

## Download

1. Go to https://www.kaggle.com/c/ieee-fraud-detection/data
2. Download `train_transaction.csv` and `train_identity.csv`
3. Place both files in this `data/` directory

Or use the Kaggle CLI:

```bash
kaggle competitions download -c ieee-fraud-detection -f train_transaction.csv -p data/
kaggle competitions download -c ieee-fraud-detection -f train_identity.csv -p data/
```

## Expected files

```
data/
├── train_transaction.csv   (~590K rows, 394 columns)
├── train_identity.csv      (~144K rows, 41 columns)
└── README.md
```

## Key columns used for Knowledge Graph

- **TransactionID** — primary key (joins both files)
- **isFraud** — fraud label (0/1), used for evaluation
- **card1** — card identifier → Card entity
- **P_emaildomain** — purchaser email domain → EmailDomain entity
- **R_emaildomain** — recipient email domain → EmailDomain entity
- **ProductCD** — product code → ProductType entity
- **addr1** — billing region → Address entity
- **DeviceType** — device type → DeviceType entity (from identity file)
