# Federated Learning Simulation and Deployment

This project contains a **Federated Learning (FL)** simulation using **FedAvg** and a **Dockerized web application** that serves the trained global model over HTTP.

---

## 🐍 Python Version
- **Python 3.9.12**

---

## ⚙️ Environment Setup

### 1. Create and activate a virtual environment
**Linux/macOS:**
```bash
python -m venv .venv && source .venv/bin/activate
```

**Windows:**
```bash
python -m venv .venv && .venv\Scripts\activate
```

### 2. Install dependencies
```bash
python -m pip install --upgrade pip && pip install -r requirements.txt
```

### 3. Verify Python version
```bash
python --version
```
Ensure it matches **3.9.12**.

---

## 📦 Data Preparation

The simulation uses **CIFAR-10** or **CIFAR-100** datasets, which are automatically downloaded at runtime.

### Example: Create non-IID client partitions
```bash
python -m fl_sim.data_partition     --dataset cifar10     --num_clients 16     --alpha 0.3     --seed 42     --out artifacts/client_distribution.csv
```

---

## 🧠 Run FL Simulation

### Example Command
```bash
python -m fl_sim.train_fedavg     --dataset cifar10     --num_clients 16     --clients_per_round 16     --rounds 50     --local_epochs 1     --batch_size 32     --lr 0.1     --optimizer sgd     --momentum 0.9     --weight_decay 5e-4     --executor thread     --max_workers 8     --model resnet18     --seed 42     --metrics_out artifacts/metrics.csv     --model_out artifacts/global_model.pt
```

The simulation uses **ThreadPoolExecutor** for concurrent local training and saves the final global model to:

```
artifacts/global_model.pt
```

---

## 🌐 Local Web Application

### Prerequisite
Ensure `artifacts/global_model.pt` exists from the simulation.

### Start the server (FastAPI example)
```bash
cd serve_app
uvicorn app:app --host 0.0.0.0 --port 8000
```

### Test locally
```bash
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@path/to/image.png"
```

---

## 🐳 Docker Build and Run (Local)

### Build the image
```bash
cd serve_app
docker build -t fl-serve:latest .
```

### Run the container
```bash
docker run --rm -p 8000:8000 fl-serve:latest
```

*(Ensure the app binds to `0.0.0.0` inside the container.)*

### Test locally
```bash
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@image.png"
```

---

## ☁️ Public Deployment on Chameleon Cloud

### 1. Provision a Chameleon bare-metal node
- Create a lease with a **Floating IP**
- Reserve a **compute.cascadelake** host
- Launch a **CC-Ubuntu** instance
- Attach your SSH key and note the **Floating IP**

### 2. Connect to the instance
```bash
ssh <user>@<Floating-IP>
```

### 3. Install Docker
Install Docker on the CC-Ubuntu instance.

---

### Option 1: Copy project using SCP
From your local machine:
```bash
scp -r /path/to/your/project <user>@<Floating-IP>:~/project
```

Then SSH into the instance:
```bash
ssh <user>@<Floating-IP>
cd ~/project/serve_app
```

Build and run Docker as shown below.

---

### Option 2: Clone project using Git
```bash
ssh <user>@<Floating-IP>
git clone <your-git-repo-url>.git ~/project
cd ~/project/serve_app
```

### Build image on the instance
```bash
docker build -t fl-serve:latest ..
```

### Run the container (public binding)
```bash
docker run -d --name fl-serve -p 8000:8000 fl-serve:latest
```

*(Ensure the app listens on `0.0.0.0` to be externally reachable.)*

---

### 4. Test from any device
```bash
curl -X POST "http://<Floating-IP>:8000/predict" -F "file=@image.png"
```

The API should return a **class label** and **confidence score**.

---

## 📁 Project Structure

```
project/
│
├── artifacts/
│   ├── client_distribution.csv
│   ├── global_model.pt
│   ├── metrics.csv
│   ├── metrics.csv.bak
│   └── figures/
│       ├── model_inference_screenshot.png
│       ├── test_curve.png
│       ├── train_curve.png
│       └── data_distribution.csv
│
├── fl_sim/
│   ├── __init__.py
│   ├── data_partition.py
│   ├── model.py
│   ├── train_fedavg.py
│   └── utils.py
│
├── serve_app/
│   ├── app.py
│   ├── Dockerfile
│   └── requirements.txt
│
├── requirements.txt
└── README.md
```

---

## ✅ Summary

- Train a **Federated Learning model** using **FedAvg**
- Serve the trained global model via **FastAPI**
- Deploy locally or on **Chameleon Cloud** using **Docker**


