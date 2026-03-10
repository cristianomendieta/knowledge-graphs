# Plano de Pesquisa — Mestrado

## Knowledge Graph Completion para Descoberta de Relações Ocultas em Redes Financeiras

---

## 1. Visão Geral do Problema

Queremos usar **link prediction em Knowledge Graphs financeiros** para descobrir relações ocultas entre entidades (empresas, contas, pessoas) que possam indicar lavagem de dinheiro — e fazer isso de forma **explicável**.

Não vamos criar um dataset do zero. A estratégia é **combinar datasets públicos existentes** e **transformá-los em formato de Knowledge Graph** (triplas), adicionando uma camada de cenários sintéticos de fraude para avaliação.

---

## 2. Estratégia de Dados

### 2.1 Datasets Públicos Disponíveis

| Dataset | O que contém | Formato | Tamanho | Por que usar |
|---------|-------------|---------|---------|-------------|
| **Elliptic** | Transações Bitcoin rotuladas como lícitas/ilícitas com grafo temporal | Grafo (nós=transações, arestas=fluxo de BTC) | ~203K nós, ~234K arestas | Já é um grafo financeiro com labels de fraude. Principal candidato. |
| **Elliptic++** | Extensão do Elliptic com endereços de carteira e atores | Grafo heterogêneo multipartido | Mais entidades que o original | Adiciona tipos de nó (endereço, ator), essencial para KG. |
| **IEEE-CIS Fraud Detection** | Transações de cartão de crédito com features tabulares | Tabular (CSV) | ~590K transações | Precisa ser convertido para grafo, mas tem labels reais de fraude. |
| **TabFormer (IBM)** | Transações de cartão sintéticas realistas | Tabular com relações | ~24M transações | Usado pela NVIDIA como benchmark para GNN fraud detection. |
| **Ethereum Fraud Detection** | Transações Ethereum rotuladas | Grafo | ~2.9K nós rotulados | Complementar, menor escala. |

### 2.2 Plano de Construção do Knowledge Graph

O passo crítico é **transformar os dados tabulares/grafos simples em um Knowledge Graph heterogêneo com triplas tipadas**. Aqui está o plano:

**Passo 1 — Escolher o dataset base**

Recomendação: **Elliptic++** como principal (já é grafo heterogêneo) + **IEEE-CIS** como complementar (mais rico em features).

**Passo 2 — Definir o schema do KG**

Tipos de nós (entidades):
- `Conta` / `Endereço` — carteira ou conta
- `Transação` — evento de movimentação
- `Ator` / `Usuário` — pessoa ou entidade controladora
- `Dispositivo` — (se disponível no dataset)
- `Comerciante` — (no IEEE-CIS)

Tipos de arestas (relações):
- `(Conta, enviou_para, Conta)`
- `(Ator, controla, Conta)`
- `(Transação, originada_de, Conta)`
- `(Transação, destinada_a, Conta)`
- `(Conta, associada_a, Dispositivo)`
- `(Conta, transacionou_com, Comerciante)`

**Passo 3 — Converter para triplas**

Cada relação vira uma tripla `(h, r, t)`:
```
(carteira_0x3f, enviou_para, carteira_0xa1)
(ator_7, controla, carteira_0x3f)
(carteira_0xa1, associada_a, carteira_0xb2)  ← link a ser previsto
```

**Passo 4 — Split para Link Prediction**

Remover uma % das arestas como "links ausentes" (test set). O modelo deve prever essas arestas. As arestas removidas que conectam entidades fraudulentas são o cenário de avaliação principal.

### 2.3 Cenários Sintéticos de Lavagem de Dinheiro

Para avaliar se o modelo detecta padrões reais de fraude, vamos injetar **cenários sintéticos** baseados em tipologias conhecidas do COAF/FATF:

1. **Empresa de fachada (Shell company):** Criar nós fictícios de empresas com transações circulares (A→B→C→A) e verificar se o modelo prevê os links ausentes.

2. **Smurfing (fracionamento):** Múltiplas pequenas transações de diferentes contas para uma mesma conta, logo abaixo do limiar de reporte.

3. **Layering (camadas):** Cadeia longa de intermediários entre a origem e o destino final do dinheiro.

O modelo deve ser capaz de prever os links que completam esses padrões, mesmo que algumas arestas tenham sido removidas.

---

## 3. Pipeline Técnico

```
┌─────────────────┐
│  Datasets       │  Elliptic++, IEEE-CIS, TabFormer
│  Públicos       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Pré-processamento  │  Limpeza, feature engineering,
│  + Conversão KG     │  conversão para triplas (h, r, t)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  KG Financeiro  │  Grafo heterogêneo com múltiplos
│  Heterogêneo    │  tipos de nó e aresta
└────────┬────────┘
         │
    ┌────┴────┐
    ▼         ▼
┌────────┐ ┌────────┐
│ KGE    │ │ GNN    │
│ Baselines │ │ Models │
│ TransE │ │ R-GCN  │
│ RotatE │ │ GAT    │
│ ComplEx│ │ GraphSAGE│
│ DistMult│ │        │
└───┬────┘ └───┬────┘
    │          │
    ▼          ▼
┌─────────────────┐
│  Avaliação      │  MRR, Hits@1/3/10, AUC-ROC, F1
│  Comparativa    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Explicabilidade │  GNNExplainer, atenção relacional,
│                 │  caminhos de raciocínio no grafo
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Estudo de Caso │  Cenários de lavagem (shell company,
│                 │  smurfing, layering)
└─────────────────┘
```

---

## 4. Ferramentas e Bibliotecas

| Etapa | Ferramenta | Para quê |
|-------|-----------|---------|
| Pré-processamento | `pandas`, `networkx` | Limpeza e conversão dos dados |
| Construção do KG | `PyKEEN` ou `DGL` | Estrutura de triplas, split train/val/test |
| KG Embeddings | `PyKEEN` | TransE, RotatE, ComplEx, DistMult |
| GNNs | `PyTorch Geometric` (PyG) | R-GCN, GAT, GraphSAGE |
| Visualização | `Neo4j` (opcional) | Exploração visual do grafo |
| Explicabilidade | `PyG` (GNNExplainer) | Subgrafos explicativos |
| Métricas | `scikit-learn`, `torchmetrics` | AUC-ROC, F1, MRR, Hits@K |

---

## 5. Métricas de Avaliação

### 5.1 Métricas de Link Prediction (KG Completion)

- **MRR (Mean Reciprocal Rank):** Média do inverso do ranking da tripla correta. Quanto mais perto de 1, melhor.
- **Hits@1 / Hits@3 / Hits@10:** % de vezes que a tripla correta aparece no top 1/3/10.

### 5.2 Métricas de Detecção de Fraude

- **AUC-ROC:** Capacidade de separar links fraudulentos de legítimos.
- **F1-Score:** Equilíbrio entre precisão e recall (importante por causa do desbalanceamento).
- **Precision / Recall:** Relevantes para o cenário de compliance (falsos positivos = investigações desnecessárias; falsos negativos = fraude não detectada).

### 5.3 Avaliação de Explicabilidade

- **Estudo de caso qualitativo:** Para cada link previsto em cenário de fraude, o modelo gera uma explicação (subgrafo, caminho, pesos de atenção). Avaliamos se a explicação é coerente com o padrão de lavagem.
- **Fidelidade da explicação:** Remover as features/arestas apontadas como importantes pelo GNNExplainer e medir a queda no score de predição (quanto maior a queda, mais fiel a explicação).

---

## 6. Cronograma Detalhado

### Meses 1-3: Fundamentação
- [ ] Leitura dos surveys principais (Cheng et al. 2024, Bian et al. 2025)
- [ ] Leitura dos papers do ASONAM 2025 (TempHypE, MultiScale Spectral GNN)
- [ ] Escrita do capítulo de fundamentação teórica
- [ ] Definição do schema do KG

### Meses 3-5: Dados + Baselines
- [ ] Download e exploração dos datasets (Elliptic++, IEEE-CIS)
- [ ] Script de conversão para formato de triplas
- [ ] Treinar baselines com PyKEEN (TransE, RotatE, ComplEx, DistMult)
- [ ] Primeiros resultados de MRR e Hits@K

### Meses 5-9: Modelos GNN
- [ ] Implementação do R-GCN para link prediction relacional
- [ ] Implementação do GAT com atenção relacional
- [ ] Implementação do GraphSAGE (cenário indutivo)
- [ ] Comparação sistemática com os baselines de KGE
- [ ] Ajuste de hiperparâmetros

### Meses 9-12: Explicabilidade + Estudo de Caso
- [ ] Integração do GNNExplainer
- [ ] Extração de caminhos de raciocínio
- [ ] Criação dos cenários sintéticos de lavagem
- [ ] Avaliação qualitativa das explicações
- [ ] Submissão de artigo (ASONAM 2026 ou BraSNAM 2026)

### Meses 12-15: Escrita da Dissertação
- [ ] Capítulos de metodologia e resultados
- [ ] Revisão com orientador
- [ ] Versão completa para banca

### Meses 15-18: Revisão e Defesa
- [ ] Ajustes finais
- [ ] Qualificação / Defesa

---

## 7. Riscos e Mitigações

| Risco | Probabilidade | Mitigação |
|-------|:---:|-----------|
| Dataset não tem granularidade suficiente para KG | Média | Usar Elliptic++ (já heterogêneo) + enriquecer com features de IEEE-CIS |
| Desempenho ruim dos KGE baselines | Baixa | É esperado que GNNs superem; KGE serve como baseline para comparação |
| GNNExplainer não gera explicações úteis | Média | Usar múltiplas técnicas (atenção do GAT + caminhos de raciocínio) como alternativa |
| Cenários de fraude muito artificiais | Média | Basear nos padrões reais do COAF/FATF; validar com literatura de compliance |
| Escopo muito amplo para mestrado | Média | Focar em 1 dataset + 2-3 modelos; a comparação sistemática já é contribuição |

---

## 8. Contribuições Esperadas

1. **Um pipeline reproduzível** para converter datasets financeiros públicos em Knowledge Graphs heterogêneos para link prediction.
2. **Análise comparativa** entre KG Embeddings clássicos e GNNs para detecção de relações ocultas em redes financeiras.
3. **Framework de explicabilidade** que justifica cada relação prevista, atendendo requisitos regulatórios.
4. **Artigo científico** submetido ao ASONAM 2026 ou BraSNAM 2026.

---

## 9. Referências-Chave para Começar

### Surveys
- Cheng et al. (2024). "GNNs for Financial Fraud Detection: A Review." Frontiers of Computer Science.
- Bian et al. (2025). "LLM-empowered KG Construction: A Survey." arXiv:2510.20345.

### Papers do ASONAM 2025 (relacionados)
- Yildiz Aktas et al. "MultiScale Spectral GNN for Fraud Detection."
- Bhullar & Kobti. "TempHypE: Time-Aware Hyperbolic KG Embeddings for Dynamic Link Prediction."
- Holagh. "Benchmarking GNN and Graph Transformer Models for Dynamic Link Prediction."

### Datasets
- Elliptic++ — https://github.com/git-disl/EllipticPlusPlus
- IEEE-CIS — https://www.kaggle.com/c/ieee-fraud-detection
- TabFormer — https://github.com/IBM/TabFormer
- FDB (Fraud Dataset Benchmark) — https://github.com/amazon-research/fraud-dataset-benchmark

### Ferramentas
- PyKEEN — https://github.com/pykeen/pykeen
- PyTorch Geometric — https://pyg.org/
- DGL — https://www.dgl.ai/
- GNNExplainer (integrado ao PyG)