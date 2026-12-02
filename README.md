# Detecção de Spam em SMS com Redes Neurais (MLP + Embeddings)

Protótipo desenvolvido para a disciplina de Redes Neurais com o objetivo de classificar automaticamente mensagens SMS como legítimas ou fraudulentas (**Spam**), utilizando representações semânticas densas e uma rede neural Perceptron Multicamadas (**MLP**).

---

## Integrantes

- Carlos Ricardo
- Igor Cerqueira
- João Amorim
- Samuel Falcão
- Thiago de Lima Gomes

---

## Conjunto de Dados

- **Fonte:** [UCI SMS Spam Collection Dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip)
- **Volume bruto:** 5.572 mensagens em inglês (86,59% Ham e 13,41% Spam).
- **Após limpeza:** 5.169 mensagens únicas (403 duplicatas removidas; 0 valores nulos).

---

## Ferramentas e Tecnologias

- **Linguagem:** Python 3
- **Ambiente:** Google Colab
- **Embeddings Semânticos:** `sentence-transformers` (`all-MiniLM-L6-v2` — vetores de 384 dimensões)
- **Deep Learning:** TensorFlow / Keras (`Sequential`, `Dense`, `Dropout`, `EarlyStopping`)
- **Pré-processamento e Baseline:** Scikit-learn (`train_test_split`, `StandardScaler`, `LogisticRegression`)
- **Manipulação e Visualização:** Pandas, NumPy, Matplotlib e Seaborn

---

## Etapas do Pipeline

1. **Coleta e Limpeza:** Download direto da base UCI, remoção de duplicatas antes do particionamento, padronização para minúsculas e limpeza de espaços extras.
2. **Divisão Estratificada (70% / 15% / 15%):**
   - Treino: 3.618 mensagens
   - Validação: 775 mensagens
   - Teste: 776 mensagens
3. **Vetorização e Escalonamento (sem vazamento de dados):** Geração dos embeddings de 384 dimensões e ajuste do `StandardScaler` exclusivamente no conjunto de treino.
4. **Baseline:** Treinamento de uma Regressão Logística como referência linear.
5. **Rede Neural (MLP):** Arquitetura `384 -> 128 (ReLU + Dropout 0.3) -> 64 (ReLU + Dropout 0.3) -> 1 (Sigmoide)`, otimizador Adam (`lr=0.001`), perda `binary_crossentropy` e `EarlyStopping` (`patience=3`).
6. **Avaliação e Demonstração:** Cálculo de Acurácia, Precisão, Recall, F1-Score, Matriz de Confusão, análise de erros e função interativa `classificar_sms()` para testar novas mensagens.

---

## Resultados (Conjunto de Teste — 776 SMS)

| Modelo | Acurácia | Precisão (Spam) | Recall (Spam) | F1-Score (Spam) |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (Regressão Logística)** | 98,58% | 93,07% | **95,92%** | 94,47% |
| **Rede Neural (MLP)** | **98,84%** | **97,85%** | 92,86% | **95,29%** |

- A **MLP** superou a baseline no **F1-Score (+0,82 p.p.)** e reduziu drasticamente os falsos positivos (apenas 2 mensagens legítimas classificadas incorretamente como spam), mantendo tempo de treinamento inferior a 7 segundos.

---

## Como Executar

### Pelo Google Colab (Recomendado)
1. Abra o arquivo `Deteccao_Spam_SMS.ipynb` no [Google Colab](https://colab.research.google.com/).
2. No menu superior, clique em Ambiente de execução > Executar tudo.
3. O notebook instalará as dependências, baixará o dataset automaticamente, treinará os modelos e executará os testes de classificação ao final.

### Localmente
```bash
https://github.com/thiagolima99/Projeto-Redes-Neurais
cd seu-repositorio
pip install sentence-transformers scikit-learn tensorflow pandas numpy matplotlib seaborn jupyter
jupyter notebook Deteccao_Spam_SMS_Colab_Enxuto.ipynb
