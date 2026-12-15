# IA26_P01_G11

## Agente inteligente de rotas para distribuição de produtos locais

Projeto 01 da unidade curricular de **Inteligência Artificial**, desenvolvido
pelo grupo **G11**. O objetivo é planear rotas para uma frota de veículos que
recolhe produtos nos produtores, os transporta para um centro de recolha e os
entrega aos clientes.

O planeamento respeita:

- janelas temporais de disponibilidade e entrega;
- capacidade máxima dos veículos;
- precedência entre recolha e entrega;
- passagem pelo armazém antes da entrega (regra configurável);
- tempos de deslocação, serviço e processamento no armazém.

O objetivo principal é minimizar os quilómetros percorridos, sem produzir
rotas inviáveis.

## Elementos do grupo

- Afonso Macedo — n.º 31554
- Diogo Rocha — n.º 29339
- Henrique Ribeiro — n.º 29325
- Rafael Matos — n.º 29343

## Estrutura do repositório

```text
.
├── data_tiny/                 # Dataset reduzido para a EDA e desenvolvimento
├── data_small/                # Dataset maior para testes de escala
├── notebooks/
│   ├── 01_Project01_G11.ipynb # Relatório e experiências do agente
│   └── 02_eda_tiny.ipynb      # Análise exploratória do dataset tiny
├── src/
│   ├── model.py               # Modelo do problema, regras e validação
│   ├── informed.py            # Greedy best-first, A* e A* ponderado
│   ├── local_search.py        # Hill Climbing com vizinhança relocate
│   ├── csp.py                 # CSP, AC-3, backtracking e heurísticas
│   └── utils.py               # Auditoria, tabelas e visualização de rotas
└── README.md
```

## Dados

Cada dataset é composto por ficheiros CSV relacionados:

| Ficheiro | Conteúdo |
| --- | --- |
| `locations.csv`, `localities.csv` | Localizações e localidades |
| `producers.csv`, `collection_centers.csv` | Produtores e centros de recolha |
| `customers.csv`, `delivery_locations.csv` | Clientes e locais de entrega |
| `products.csv`, `orders.csv`, `order_items.csv` | Produtos, pedidos e respetivos itens |
| `vehicles.csv` | Veículos, capacidade, velocidade e centro de recolha |
| `distance_matrix.csv` | Distâncias e tempos entre localizações |
| `rules.csv` | Tempos e regras operacionais do modelo |

O ficheiro `rules.csv` existe atualmente em `data_small/`. O notebook de EDA
usa `data_tiny/`; para executar o planeamento nesse dataset é necessário
disponibilizar também as regras ou alterar `DATA_DIR` no notebook para
`../data_small/`.

## Métodos implementados

### Pesquisa informada

`src/informed.py` implementa:

- Greedy best-first search;
- A* com heurística admissível;
- A* ponderado;
- heurística informativa não admissível;
- deteção de estados sem saída e limite de expansões.

### Pesquisa local

`src/local_search.py` implementa Hill Climbing com melhoria da solução através
da realocação de pedidos entre veículos. A solução inicial pode ser obtida por
um dos métodos de pesquisa informada ou pelo CSP.

### Problema de satisfação de restrições

`src/csp.py` modela cada pedido como uma variável cujo domínio é o conjunto de
veículos possíveis. Inclui:

- consistência de arco AC-3;
- backtracking;
- seleção MRV;
- forward checking;
- ordenação LCV;
- penalização opcional para equilibrar a carga.

## Instalação

É recomendado usar Python 3.10 ou superior e um ambiente virtual:

```bash
python -m venv .venv
```

No Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Instale as dependências:

```bash
python -m pip install pandas matplotlib jupyter
```

## Execução

A partir da raiz do repositório:

```bash
jupyter notebook
```

Depois:

1. Abra `notebooks/02_eda_tiny.ipynb` para consultar a análise exploratória.
2. Abra `notebooks/01_Project01_G11.ipynb` para executar o relatório principal.
3. Execute as células pela ordem apresentada.
4. Para testar o dataset maior, altere `SMALL_DIR` ou `DATA_DIR` para
   `../data_small/` nas células de configuração.

Os notebooks adicionam automaticamente `src/` ao caminho de importação e
carregam os CSV através da classe `Problem`, em `src/model.py`.

## Validação das soluções

As funções de `src/utils.py` permitem:

- apresentar o horário e a carga de cada veículo (`mostrar_rotas`);
- resumir quilómetros e pedidos por veículo (`resumo_rotas`);
- auditar independentemente as restrições (`auditar`);
- desenhar as rotas no mapa (`desenhar_rotas`);
- detalhar cada perna da rota (`detalhar_rota`).

Uma solução deve ser sempre validada com `auditar` antes de ser comparada com
outras soluções.

## Configuração da regra do armazém

Por omissão, `Problem(..., via_depot=True)` exige que os produtos passem pelo
centro de recolha entre a recolha e a entrega. Para estudar o cenário de
entrega direta, o notebook usa `Problem(..., via_depot=False)`.

## Repositório

[Aceder ao repositório no GitHub](https://github.com/Diogo193/IA26_P01_G11)

O repositório deve ser partilhado com a conta institucional do docente (IPCA),
conforme solicitado para a entrega.

## Identificação

- **Grupo:** G11
- **Projeto:** IA26_P01
