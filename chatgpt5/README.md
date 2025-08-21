# ChatGPT 5 Solution
This is the solution to prompting ChatGPT 5 to guide me in creating and training a neural network project to identify images of plants. 

Dataset: 

https://www.kaggle.com/datasets/emmarex/plantdisease

Build Dockerfile: `docker build -t plant-classifier .`
If running on Apple Silicon add:  `--platform linux/amd64` 

Run Docker Container add mount Plant Village dataset: `docker run -it --rm -v $(pwd)/data:/app/data plant-classifier`

