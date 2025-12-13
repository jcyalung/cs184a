# Leukemic Cell Classification from Blood Smears via CNN and ViT

Written by Farin Soriano and Joshua Yalung.


## How to run the program
You can install all the required dependencies in `requirements.txt` by running the following:

```bash
pip install requirements.txt
```

Now navigate to `project.ipynb` with a kernel that has all the dependencies from `requirements.txt`. 

All code cells from `Required Libraries` to `Model Comparison` will be code cells dependent on 1 of 2 datasets: Kaggle, or AML.

If you would like to train models on separate datasets, change this line in `Processing Data into Dataset`:

```python
# switch this if you would like to test on different datasets
DATA_DIR = 'datasets/aml'
```

Then run all cells in order.