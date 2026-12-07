# Análise estatística e análise de erros

Scripts e resultados das Seções 5.4 (*Statistical Analysis*) e 5.5 (*Error Analysis*) do artigo submetido ao ICEIS 2027.

## Requisitos

Python 3 com `numpy`, `pandas`, `scipy`, `scikit-learn` e `emoji`.

## Ordem de execução

Rode os comandos a partir desta pasta. Os scripts leem os dados de `../Datasets`, `../Dicionário`, `../Bert` e `../LLMs`, e gravam as saídas em `resultados/`.

```bash
python run_cv.py wpp        # validação cruzada dos modelos clássicos (WhatsApp)
python run_cv.py telegram   # validação cruzada dos modelos clássicos (Telegram); demora mais (Gradient Boosting)
python stats.py             # Friedman + Nemenyi, t-test corrigido (Holm) e McNemar exato
python errors.py            # análise de erros
```

## O que cada script faz

- **`run_cv.py <wpp|telegram>`**
  - Validação cruzada estratificada em 5 folds (`shuffle=True`, `random_state=42`). São os mesmos folds usados no fine-tuning dos modelos BERT em `../Bert`.
  - Avalia as melhores configurações clássicas, com os vetorizadores ajustados apenas nos folds de treino.
  - Gera as predições out-of-fold.
  - Treina nas 2.400 mensagens que não pertencem ao conjunto de teste das LLMs e prediz as 600 mensagens desse conjunto.
- **`stats.py`**
  - Teste de Friedman com pós-teste de Nemenyi (Demšar, 2006).
  - *Corrected resampled t-test* (Nadeau & Bengio, 2003) com correção de Holm, comparando o melhor modelo com os demais nos mesmos folds.
  - McNemar exato com correção de Holm entre o melhor modelo clássico e cada configuração de LLM, nas mesmas 600 mensagens.
- **`errors.py`**
  - Recall em preconceito explícito (mensagem contém um termo exato do PrejudicePT-br) versus implícito.
  - Taxa de falsos positivos com e sem termos do dicionário.
  - Recall por categoria do dicionário.
  - Comparação entre o melhor modelo clássico e a melhor LLM.
  - Os radicais com curinga (por exemplo, `nov*`) são ignorados, porque casam com quase todas as mensagens.

## Arquivos em `resultados/`

| Arquivo | Conteúdo |
|---|---|
| `cv_folds_*.csv` | F1, precisão e recall por fold de cada configuração clássica |
| `cv_f1_matrix_*.csv` | Matriz fold × modelo (clássicos e BERT fine-tuned) usada nos testes |
| `nemenyi_*.csv` | p-valores do pós-teste de Nemenyi |
| `summary.json` | Friedman, ranks médios, CD e t-tests corrigidos |
| `oof_*.csv` | Predições out-of-fold dos modelos clássicos |
| `llmset_classical_*.csv` | Predições dos modelos clássicos nas 600 mensagens de teste das LLMs |
| `llmset_scores_*.csv` | Métricas de cada modelo nessas 600 mensagens |
| `mcnemar_*.csv` | McNemar exato (clássico vs. cada LLM, e few-shot vs. demais estratégias) |
| `errors_*.csv` | Mensagens erradas pelo melhor modelo clássico, com tipo de erro e categorias do dicionário |
| `errors_llmset_*.csv` | Erros do clássico e da melhor LLM nas 600 mensagens |
| `errors_summary.json` | Estatísticas da análise de erros (Fisher, Mann-Whitney) |
| `tab_cv.tex`, `tab_mcnemar.tex` | Tabelas 5 e 6 do artigo |
