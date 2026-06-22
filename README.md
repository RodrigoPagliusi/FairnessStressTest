# Fairness Stress Test (Testes de Estresse de Justeza em Modelos de Aprendizado de Máquina)

Este repositório contém a base de código e os recursos associados à Dissertação de Mestrado de **Rodrigo Pereira Pagliusi**. O objetivo deste projeto é realizar testes de estresse em modelos de Machine Learning (ML) para analisar a sua resiliência e comportamento quanto a métricas de **justeza (fairness)** sob a introdução controlada de viés (injustiça artificial).

---

## 📂 Estrutura do Repositório

O projeto está organizado da seguinte forma:

```text
├── Codigos/
│   ├── main.py                # Ponto de entrada para execução dos experimentos e geração de plots
│   ├── data_processor.py      # Processamento, divisão de dados e inserção de ruído/viés (label flipping)
│   ├── model_trainer.py       # Treinamento e otimização de hiperparâmetros dos estimadores e classificadores
│   ├── evaluator.py           # Avaliação de métricas tradicionais e de justeza (fairness)
│   ├── visualizer.py          # Criação e renderização de gráficos comparativos
│   ├── obter_medias.py        # Consolidação e cálculo de médias dos resultados obtidos
│   ├── config_params.json     # Parâmetros gerais dos experimentos (folds, seeds, thresholds, etc.)
│   ├── config_datasets.json   # Configurações específicas de cada base de dados utilizada
│   └── config_models.json     # Definição dos modelos estimadores e classificadores avaliados
├── datasets/                  # Diretório destinado ao armazenamento das bases de dados (ex: Adult, Compass, etc.)
├── .gitignore                 # Arquivos e pastas ignorados pelo Git (como caches e logs)
└── Dissertacao_Mestrado_Rodrigo_Pagliusi.pdf  # Dissertação completa do Mestrado contendo a fundamentação e análises
```

---

## ⚙️ Funcionamento e Metodologia

O pipeline do experimento realiza as seguintes etapas estruturadas:

1. **Processamento de Dados**: Carregamento, codificação de atributos categóricos, normalização e divisão dos conjuntos de dados em múltiplos *folds* para validação cruzada.
2. **Introdução de Viés**: Introdução controlada de injustiça no conjunto de treinamento utilizando diferentes métodos de inversão de rótulos (*label flipping*):
   - **Low**: Inversão focada nas amostras com menor probabilidade/confiança.
   - **High**: Inversão focada nas amostras com maior probabilidade/confiança.
   - **Random**: Inversão aleatória de rótulos.
   - Os limiares de inversão (*thresholds*) testados são parametrizados (ex: `0.05`, `0.10`, `0.15`, `0.20`).
3. **Treinamento e Ajuste**: Ajuste fino de hiperparâmetros dos classificadores e estimadores baseados nos dados originais e modificados.
4. **Avaliação**: Cálculo de métricas de performance (Acurácia, F1-Score, AUC) emparelhadas com métricas de justeza (como Paridade Demográfica, Igualdade de Oportunidades, etc.) frente aos atributos sensíveis especificados.
5. **Visualização**: Consolidação das médias experimentais e plotagem dos gráficos de estresse para interpretação da degradação das métricas.

---

## 🚀 Como Executar

### Pré-requisitos
Certifique-se de ter o Python 3.8+ instalado e as dependências necessárias instaladas no seu ambiente virtual.

### Execução dos Experimentos
Para rodar a bateria de testes configurada no arquivo `config_params.json`, execute:
```bash
python Codigos/main.py
```

### Apenas Geração de Gráficos
Caso queira gerar apenas as visualizações com base em resultados já processados anteriormente:
```bash
python Codigos/main.py --generate_plots
```

---

## 📄 Dissertação de Mestrado
Para compreender detalhadamente a fundamentação teórica, a modelagem dos experimentos, a justificativa da metodologia e a discussão aprofundada dos resultados, consulte o arquivo PDF presente na raiz deste repositório:
👉 **[Dissertacao_Mestrado_Rodrigo_Pagliusi.pdf](Dissertacao_Mestrado_Rodrigo_Pagliusi.pdf)**
