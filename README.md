# Perfil Meteorológico do Aeroporto de Navegantes

Projeto de análise exploratória das condições meteorológicas observadas no Aeroporto Internacional de Navegantes (SBNF) em 2026. O estudo procura identificar padrões de temperatura, umidade, pressão, vento, nebulosidade e chuva, com atenção especial às condições associadas a nevoeiro e interrupções operacionais.

## Objetivos

- Organizar e tratar os registros meteorológicos da estação de Navegantes.
- Descrever o perfil meteorológico do período analisado.
- Comparar dias normais com datas conhecidas de fechamento do aeroporto.
- Explorar agrupamentos e anomalias meteorológicas.
- Preparar uma base reproduzível para um futuro dashboard interativo.

## Estrutura

```text
data/raw/          Dados originais, preservados sem alterações
data/processed/    Dados tratados usados nas análises
notebooks/         Exploração e desenvolvimento no Jupyter/Colab
src/               Scripts reproduzíveis de limpeza e análise
visualizations/    Gráficos exportados
dashboard/         Aplicação interativa (próxima etapa)
docs/              Conclusões e documentação complementar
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

## Metodologia atual

A análise consolida as observações por dia, cria indicadores meteorológicos, calcula um escore exploratório de risco de nevoeiro e aplica KMeans, PCA e Isolation Forest para investigar padrões e anomalias.

## Limitações

O escore de risco utiliza pesos definidos de forma exploratória. Como há poucas datas de fechamento registradas, os resultados não constituem um modelo preditivo validado nem demonstram causalidade. As fontes das ocorrências operacionais ainda devem ser documentadas.

## Próximas etapas

- Validar a qualidade e a cobertura temporal dos dados.
- Exportar e documentar os gráficos principais.
- Registrar as fontes dos dados e dos fechamentos.
- Desenvolver um dashboard em Streamlit.
- Elaborar o documento de conclusão.
