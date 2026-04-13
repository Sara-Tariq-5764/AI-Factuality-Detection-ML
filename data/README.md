# Dataset Information

## Files

- `train.json` - Training dataset (21,021 examples) - **Not included due to size**
- `test.json` - Test dataset (2,000 examples) - **Not included due to size**
- `submission.json` - Final competition predictions

## Download Instructions

Due to GitHub file size limits, the training and test datasets are not included in this repository.

To obtain the data:
1. Visit the [Data4Good Competition page](#)
2. Download `train.json` and `test.json`
3. Place them in this `data/` directory

## Data Schema
```json
{
  "id": 1,
  "question": "What is photosynthesis?",
  "context": "Photosynthesis is the process...",
  "answer": "Plants use sunlight to make food...",
  "type": "factual"
}
```

## Class Distribution

| Class | Count | Percentage |
|-------|-------|------------|
| Factual | 12,500 | 59.4% |
| Contradiction | 5,200 | 24.7% |
| Irrelevant | 3,321 | 15.8% |

**Total**: 21,021 examples