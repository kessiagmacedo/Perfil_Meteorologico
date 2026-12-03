# Perfil Meteorológico do Aeroporto de Navegantes

Projeto de análise exploratória das condições meteorológicas observadas no Aeroporto Internacional de Navegantes (SBNF) em 2026. O estudo procura identificar padrões de temperatura, umidade, pressão, vento, nebulosidade e chuva, com atenção especial às condições associadas a nevoeiro e interrupções operacionais.

![Visão geral do dashboard](readme_dashboard/docs/images/01_visao_geral.png)

## Objetivos

- Organizar e tratar os registros meteorológicos da estação de Navegantes.
- Descrever o perfil meteorológico do período analisado.
- Comparar dias normais com datas conhecidas de fechamento do aeroporto.
- Explorar agrupamentos e anomalias meteorológicas.
- Disponibilizar os resultados em um dashboard interativo e reproduzível.

## Estrutura

```text
data/raw/          Dados originais, preservados sem alterações
data/processed/    Dados tratados usados nas análises
notebooks/         Exploração e desenvolvimento no Jupyter/Colab
src/               Scripts reproduzíveis de limpeza e análise
dashboard/         Aplicação interativa em Streamlit
visualizations/    Gráficos exportados (ignorados pelo Git)
docs/              Conclusões, documentação complementar e imagens do README
```

## Como executar

Requer Python 3.10 ou superior. Na raiz do projeto:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/limpeza.py
python src/analise.py
```

O script de limpeza lê `data/raw/clima_navegantes_2026.csv` e recria `data/processed/tabela_limpa.csv`.

### Dashboard

Com o ambiente ativado, ainda na raiz do projeto:

```bash
streamlit run dashboard/app.py
```

O navegador abre em `http://localhost:8501`. O dashboard lê `data/processed/tabela_limpa.csv`; se o arquivo não existir, ele oferece um campo para enviar a tabela limpa.

## Dados

| Item | Valor |
| --- | --- |
| Estação | Aeroporto Internacional de Navegantes (SBNF) |
| Período | 01/01/2026 a 04/08/2026 |
| Leituras usadas | 00h, 12h e 18h UTC |
| Dias com observação | 215 de 216 (sem leituras em 01/03/2026) |
| Datas de fechamento registradas | 06/05, 17/07 e 27/07/2026 |

## Dashboard

A barra lateral permite filtrar o período e ajustar os pesos do escore de nevoeiro e o percentil usado como limiar de alerta. O escore é sempre normalizado sobre o ano inteiro; o filtro de período só recorta a exibição.

### Visão geral

Indicadores do período, temperatura diária (mínima, média e máxima), chuva acumulada por mês e resumo mensal. As datas de fechamento aparecem como linhas pontilhadas vermelhas.

### Variáveis

Série diária de qualquer variável com média móvel de 7 dias, distribuição por mês, correlação entre as leituras horárias e relação entre temperatura e umidade por horário.

![Aba Variáveis](readme_dashboard/docs/images/02_variaveis.png)

### Vento

Rosa dos ventos por classe de velocidade e distribuição da velocidade por horário da leitura.

![Aba Vento](readme_dashboard/docs/images/03_vento.png)

### Nevoeiro e fechamentos

Escore exploratório de risco de nevoeiro dia a dia, detalhes das datas de fechamento, comparação entre dias de fechamento e dias normais e ranking dos dias de maior risco.

![Aba Nevoeiro e fechamentos](readme_dashboard/docs/images/04_nevoeiro_fechamentos.png)

### Padrões e anomalias

Agrupamento por KMeans e detecção de anomalias por Isolation Forest, projetados no plano das duas primeiras componentes do PCA. O número de clusters e a proporção esperada de anomalias são ajustáveis.

![Aba Padrões e anomalias](readme_dashboard/docs/images/05_padroes_anomalias.png)

### Qualidade dos dados

Mapa de cobertura com o número de leituras por dia e contagem de valores ausentes por variável.

![Aba Qualidade dos dados](readme_dashboard/docs/images/06_qualidade_dados.png)

## Metodologia

A análise consolida as observações por dia e cria indicadores como umidade máxima, vento médio, nebulosidade média, pressão média, chuva diária e amplitude térmica.

O escore exploratório de risco de nevoeiro (0 a 10) combina quatro componentes normalizados:

| Componente | Peso padrão |
| --- | --- |
| Umidade máxima | 0,40 |
| Calmaria (vento médio baixo) | 0,30 |
| Nebulosidade média | 0,20 |
| Pressão média | 0,10 |

Os dias acima do percentil 90 do escore são tratados como dias de risco elevado. Para investigar padrões e anomalias, o projeto aplica KMeans (k = 4), PCA e Isolation Forest (contaminação de 5%) sobre umidade, vento, nebulosidade, pressão, chuva e temperatura padronizados.

## Principais observações

- Comparados aos dias normais, os dias de fechamento tiveram umidade máxima mais alta (96% contra 86,5%), vento médio mais fraco (2,6 contra 3,5 m/s) e nenhuma chuva.
- O escore médio nos dias de fechamento (7,9) ficou acima da média dos dias normais (6,2).
- Mesmo assim, nenhum dos três fechamentos passou do percentil 90 (8,2): os escores foram 8,1, 7,9 e 7,7. Com os pesos atuais, o escore indica uma tendência, mas não separa os dias de fechamento.
- O risco calculado cresce de maio a julho, acompanhando a queda de temperatura e o aumento da umidade.

## Limitações

O escore de risco utiliza pesos definidos de forma exploratória. Como há poucas datas de fechamento registradas, os resultados não constituem um modelo preditivo validado nem demonstram causalidade. As fontes das ocorrências operacionais ainda devem ser documentadas.

## Próximas etapas

- Registrar as fontes dos dados e dos fechamentos.
- Revisar os pesos do escore à luz dos dias de fechamento.
- Exportar e documentar os gráficos principais.
- Publicar o dashboard (por exemplo, no Streamlit Community Cloud).
- Elaborar o documento de conclusão.
