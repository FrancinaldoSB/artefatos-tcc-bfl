# script_pow_energy_drift.py
import time
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
import pandas as pd

from flex.datasets import load
from flex.pool import init_server_model, fed_avg, set_aggregated_weights
from flex.model import FlexModel
from flex.data import Dataset
from flexBlock.pool import PoWBlockchainPool
from flexBlock.pool.decorators import deploy_miner_model, send_weights_to_miner

# ==========================================
# 🧩 1. FUNÇÃO DE ENERGIA (BASEADA NO ARTIGO TRAN ET AL. 2019)
# ==========================================
# Tran et al. (2019), Eq. (8) e legenda da Fig. 1.
# DOI: 10.1109/INFOCOM.2019.8737464. O coeficiente efetivo é ALPHA_CMOS/2.
ALPHA_CMOS = 2e-28
FREQ_HZ = 1.5e9  # Hipótese homogênea deste estudo; não é uma medição de clock.


def calculate_energy_from_article(elapsed_time, num_miners):
    """Estima E=(alpha/2)*f^3*T*N, em J, para a rodada completa.

    A expressão de potência decorre de E_cmp/T_cmp em Tran et al. (2019).
    Aplicá-la ao tempo integral de rodada é uma aproximação deste estudo.
    """
    power_watts = (ALPHA_CMOS / 2) * FREQ_HZ**3
    return power_watts * elapsed_time * num_miners

# ==========================================
# 🧩 2. DICIONÁRIO DE MÉTRICAS AMPLIADO
# ==========================================
metrics = {
    "round": [],
    "accuracy": [],
    "loss": [],
    "time": [],
    "miners": [],
    "blocks": [],
    "weight_drift": [],
    "blocks_per_sec": [],
    # --- Novas Métricas de Energia ---
    "energy_round": [],       # Energia gasta nesta rodada específica
    "energy_accumulated": [], # Soma total de energia até esta rodada
}

def compute_weight_drift(w1, w2):
    drift = 0.0
    for a, b in zip(w1, w2):
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            drift += (a - b).norm().item()
    return drift

# Configurações Gerais
QUANT_MINERS = 10
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load dataset e modelo (Inalterado)
flex_dataset, test_data = load("federated_emnist", return_test=True, split="digits")
mnist_transforms = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])

class SimpleNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, num_classes)
    def forward(self, x):
        x = self.flatten(x); x = F.relu(self.fc1(x)); return F.log_softmax(self.fc2(x), dim=1)

@init_server_model
def build_server_model():
    server_flex_model = FlexModel()
    server_flex_model["model"] = SimpleNet()
    server_flex_model["criterion"] = torch.nn.CrossEntropyLoss()
    server_flex_model["optimizer_func"] = torch.optim.Adam
    server_flex_model["optimizer_kwargs"] = {}
    return server_flex_model

pool = PoWBlockchainPool(fed_dataset=flex_dataset, init_func=build_server_model, number_of_miners=QUANT_MINERS)

# Monkey Patch PoW (Inalterado)
if isinstance(pool, PoWBlockchainPool):
    def patched_consensus(*args, **kwargs):
        miner_keys = list(pool.aggregators._models.keys())
        previous_block = pool.blockchain.get_last_block()
        nonce = 0
        selected_miner_index = 0
        while True:
            computed_hash = previous_block.compute_hash(nonce=nonce)
            if computed_hash[: previous_block.target_zeroes] == "0" * previous_block.target_zeroes:
                break
            nonce += 1
            selected_miner_index = (selected_miner_index + 1) % len(miner_keys)
        pool._last_nonce = nonce 
        return miner_keys[selected_miner_index]
    pool.consensus_mechanism = patched_consensus

# Funções auxiliares train/evaluate (Inalteradas)
def train(client_flex_model: FlexModel, client_data: Dataset):
    train_dataset = client_data.to_torchvision_dataset(transform=mnist_transforms)
    client_dataloader = DataLoader(train_dataset, batch_size=20)
    model = client_flex_model["model"].train().to(device)
    optimizer = client_flex_model["optimizer_func"](model.parameters(), **client_flex_model["optimizer_kwargs"])
    criterion = client_flex_model["criterion"]
    for imgs, labels in client_dataloader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad(); loss = criterion(model(imgs), labels); loss.backward(); optimizer.step()

@send_weights_to_miner
def get_clients_weights(client_flex_model: FlexModel):
    weight_dict = client_flex_model["model"].state_dict()
    return [weight_dict[name] for name in weight_dict]

@set_aggregated_weights
def set_agreggated_weights_to_server(server_flex_model: FlexModel, aggregated_weights):
    with torch.no_grad():
        weight_dict = server_flex_model["model"].state_dict()
        for layer_key, new in zip(weight_dict, aggregated_weights):
            weight_dict[layer_key].copy_(new)

def evaluate_global_model(server_flex_model: FlexModel, test_data: Dataset):
    model = server_flex_model["model"].eval().to(device)
    test_acc, total_count = 0, 0
    test_dataset = test_data.to_torchvision_dataset(transform=mnist_transforms)
    test_dataloader = DataLoader(test_dataset, batch_size=256)
    with torch.no_grad():
        for data, target in test_dataloader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.data.max(1, keepdim=True)[1]
            test_acc += pred.eq(target.data.view_as(pred)).long().cpu().sum().item()
            total_count += target.size(0)
    return test_acc / total_count, 0.0

@deploy_miner_model
def copy_server_model_to_clients(server_flex_model: FlexModel):
    return copy.deepcopy(server_flex_model)

# === LOOP DE TREINAMENTO ===
def train_until_acc(acc_target: float, clients_train: int):
    i = 0
    while i < 10:
        i += 1
        print(f"\nRunning round: {i}")
        start = time.time()

        pool.servers.map(copy_server_model_to_clients, pool.clients)
        selected_clients = pool.clients.select(clients_train)
        selected_clients.map(train)
        pool.aggregators.map(get_clients_weights, selected_clients)

        pool.aggregate(fed_avg, set_agreggated_weights_to_server, 
                       eval_function=lambda m, d: evaluate_global_model(m, d)[0],
                       eval_dataset=test_data, accuracy=acc_target)

        first_server = list(pool.servers._models.values())[0]
        acc_val, loss_val = evaluate_global_model(first_server, test_data)
        elapsed = time.time() - start

        # ==========================================
        # 🧩 CÁLCULO E COLETA DE MÉTRICAS
        # ==========================================
        energy_this_round = calculate_energy_from_article(elapsed, QUANT_MINERS)
        
        metrics["round"].append(i)
        metrics["accuracy"].append(acc_val)
        metrics["loss"].append(loss_val)
        metrics["time"].append(elapsed)
        metrics["miners"].append(QUANT_MINERS)
        metrics["blocks"].append(len(pool.blockchain.chain))
        
        # Energia
        metrics["energy_round"].append(energy_this_round)
        total_energy = sum(metrics["energy_round"])
        metrics["energy_accumulated"].append(total_energy)

        # Drift e Throughput
        wd = compute_weight_drift(pool.blockchain.chain[-1].weights, pool.blockchain.chain[-2].weights) if len(pool.blockchain.chain) >= 2 else 0.0
        metrics["weight_drift"].append(wd)
        metrics["blocks_per_sec"].append(len(pool.blockchain.chain) / sum(metrics["time"]))

        print(f"Energia Rodada: {energy_this_round:.2f} J | Acumulada: {total_energy:.2f} J")
        print(f"Accuracy: {acc_val:.4f} | Tempo: {elapsed:.2f}s")

if __name__ == "__main__":
    train_until_acc(acc_target=0.6, clients_train=20)
    pd.DataFrame(metrics).to_csv("metrics_pow_energy_tran2019.csv", index=False)
    print("✅ Métricas salvas em metrics_pow_energy_tran2019.csv")