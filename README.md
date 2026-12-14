# AI305 – Saudi Arabia Used Cars (Fall 2026)

Exploratory analysis, price regression, classification and a Dockerized API for the
[Saudi Arabia Used Cars dataset](https://www.kaggle.com/datasets/turkibintalib/saudi-arabia-used-cars-dataset) (syarah.com, 8,248 listings).

## Repository layout
| Path | Content |
|---|---|
| `01_eda.ipynb` | Task 1 – data exploration, data issues, cleaning rules, train/test split |
| `02_regression.ipynb` | Task 2 – price prediction (Linear Regression, Decision Tree, Random Forest, SVR, MLP) |
| `03_classification.ipynb` | Task 3 – `Options` and `Gear_Type` classification (Logistic Regression, Decision Tree, Random Forest, SVM, MLP) |
| `src/prep.py` | Cleaning and preprocessing shared by the notebooks and the API |
| `app/main.py` | Task 4 – FastAPI app |
| `models/` | Final models (`.joblib`) with their metadata and test scores (`.json`) |
| `figures/`, `results/` | Charts and metric tables produced by the notebooks |
| `scripts/test_endpoints.py` | Calls both endpoints and checks the answers |
| `data/` | Local copy of `UsedCarsSA_Unclean_EN.csv`, used if Kaggle can't be reached |

## Running the API with Docker
```bash
docker build -t ai305-cars-api .
docker run -d --name cars-api -p 8000:8000 ai305-cars-api

python scripts/test_endpoints.py     # call and check both endpoints
docker logs cars-api                 # show the container's logs
docker logs -f cars-api              # ...or follow them live
```
Interactive docs (try the endpoints in the browser): http://localhost:8000/docs

Stop and remove the container: `docker rm -f cars-api`

## Endpoints
| Route | Model | Input | Output |
|---|---|---|---|
| `GET /` | – | – | status and the test scores of both models |
| `POST /predict/price` | SVR (best regressor, R² 0.76) | car attributes | predicted price in SAR + typical range (±12%) |
| `POST /predict/gear` | Random Forest (best classifier, macro-F1 0.87) | car attributes + price | `Automatic` / `Manual` + class probabilities |

Example:
```bash
curl -X POST localhost:8000/predict/price -H "Content-Type: application/json" -d '{"Make":"Toyota","Type":"Camry","Year":2018,"Origin":"Saudi","Color":"White","Options":"Full","Engine_Size":2.5,"Fuel_Type":"Gas","Mileage":90000,"Region":"Riyadh","Gear_Type":"Automatic"}'
```

## Re-running the notebooks
```bash
pip install -r requirements-dev.txt
jupyter notebook
```
The notebooks save the final models to `models/`. After retraining, rebuild the Docker image to deploy them.
