# Final Topic Modeling Decision Summary

Generated on: `2026-07-07 11:24:02`

## 1. Current Status

- Completed configurations: **324 / 324**
- Number of topics: **3**
- Number of embedding models: **9**
- UMAP dimensions tested: `[np.int64(2), np.int64(5), np.int64(10)]`
- Alignment thresholds tested: `[np.float64(0.5), np.float64(0.7)]`
- HDBSCAN min cluster sizes tested: `[np.int64(5), np.int64(10)]`
- Detailed output files validated: **324 summaries, 324 trajectories, 324 lineages, 324 window summaries**
- Heavy text columns removed from run outputs: **text** and **concat_text**
- Final run storage after cleaning: around **11 GB**

Failure status: **no failed runs reported**.

## 2. Global Result Summary by Topic

| topic_label                 | n_configs | n_articles | mean_silhouette | max_silhouette | mean_noise | min_noise | mean_TOA | max_TOA | mean_pct_TOA | max_pct_TOA | mean_theta_p90 |
| --------------------------- | --------- | ---------- | --------------- | -------------- | ---------- | --------- | -------- | ------- | ------------ | ----------- | -------------- |
| Drug Discovery              | 108       | 1.671e+05  | 0.4775          | 0.588          | 0.4242     | 0.3108    | 7763     | 11132   | 4.645        | 6.661       | 10.2           |
| Neural Networks             | 108       | 1.725e+05  | 0.4639          | 0.5665         | 0.4598     | 0.3332    | 8639     | 12050   | 5.007        | 6.984       | 11.99          |
| Graph Neural Networks / GNN | 108       | 3.393e+04  | 0.5612          | 0.6568         | 0.3683     | 0.2676    | 1745     | 2218    | 5.142        | 6.536       | 5.037          |

## 3. Best Configurations and Trade-offs

Important: the best configuration depends on the objective. Silhouette, low noise, TOA yield, and cluster structure are not redundant metrics.

| topic                       | criterion          | config_id | model                                 | umap_dim | align | mcs | silhouette | noise  | n_TOA | pct_TOA | theta_p90 |
| --------------------------- | ------------------ | --------- | ------------------------------------- | -------- | ----- | --- | ---------- | ------ | ----- | ------- | --------- |
| Drug Discovery              | best silhouette    | 261       | multilingual_e5_large                 | 10       | 0.5   | 10  | 0.588      | 0.4409 | 6926  | 4.144   | 10        |
| Drug Discovery              | lowest final noise | 231       | paraphrase_multilingual_mpnet_base_v2 | 2        | 0.7   | 10  | 0.3533     | 0.3108 | 7076  | 4.234   | 11        |
| Drug Discovery              | highest TOA share  | 240       | labse                                 | 2        | 0.5   | 5   | 0.3447     | 0.4246 | 11132 | 6.661   | 11        |
| Neural Networks             | best silhouette    | 7         | paraphrase_multilingual_minilm_l12_v2 | 5        | 0.7   | 10  | 0.5665     | 0.4644 | 6133  | 3.555   | 12        |
| Neural Networks             | lowest final noise | 15        | paraphrase_multilingual_mpnet_base_v2 | 2        | 0.7   | 10  | 0.3701     | 0.3332 | 7874  | 4.564   | 13        |
| Neural Networks             | highest TOA share  | 25        | labse                                 | 2        | 0.5   | 10  | 0.3139     | 0.4619 | 12050 | 6.984   | 14        |
| Graph Neural Networks / GNN | best silhouette    | 163       | snowflake_arctic_embed_l_v2           | 5        | 0.7   | 10  | 0.6568     | 0.4013 | 1985  | 5.85    | 5         |
| Graph Neural Networks / GNN | lowest final noise | 183       | qwen3_embedding_0_6b                  | 2        | 0.7   | 10  | 0.5813     | 0.2676 | 1790  | 5.275   | 5         |
| Graph Neural Networks / GNN | highest TOA share  | 151       | multilingual_e5_large                 | 5        | 0.7   | 10  | 0.602      | 0.3601 | 2218  | 6.536   | 6         |

### Configurations selected by the current ranking script

| config_id | topic_label                 | model_slug                  | umap_dim | alignment_threshold | hdbscan_min_cluster_size | n_articles | n_final_clusters | final_noise_ratio | silhouette_sampled_final_window | theta_integrat_p90 | n_TOA | rank_score |
| --------- | --------------------------- | --------------------------- | -------- | ------------------- | ------------------------ | ---------- | ---------------- | ----------------- | ------------------------------- | ------------------ | ----- | ---------- |
| 312       | Drug Discovery              | all_mpnet_base_v2           | 2        | 0.5                 | 5                        | 167125     | 4582             | 0.3951            | 0.4262                          | 9                  | 8106  | -45.85     |
| 252       | Drug Discovery              | multilingual_e5_large       | 2        | 0.5                 | 5                        | 167125     | 4644             | 0.4046            | 0.3965                          | 10                 | 8817  | -46.43     |
| 254       | Drug Discovery              | multilingual_e5_large       | 2        | 0.7                 | 5                        | 167125     | 4644             | 0.4046            | 0.3965                          | 10                 | 8817  | -46.43     |
| 240       | Drug Discovery              | labse                       | 2        | 0.5                 | 5                        | 167125     | 5240             | 0.4246            | 0.3447                          | 11                 | 11132 | -52.32     |
| 242       | Drug Discovery              | labse                       | 2        | 0.7                 | 5                        | 167125     | 5240             | 0.4246            | 0.3447                          | 11                 | 11132 | -52.32     |
| 180       | Graph Neural Networks / GNN | qwen3_embedding_0_6b        | 2        | 0.5                 | 5                        | 33933      | 885              | 0.304             | 0.5628                          | 4                  | 1567  | -9.109     |
| 156       | Graph Neural Networks / GNN | snowflake_arctic_embed_l_v2 | 2        | 0.5                 | 5                        | 33933      | 901              | 0.3428            | 0.5514                          | 5                  | 1695  | -9.219     |
| 158       | Graph Neural Networks / GNN | snowflake_arctic_embed_l_v2 | 2        | 0.7                 | 5                        | 33933      | 901              | 0.3428            | 0.5514                          | 5                  | 1695  | -9.219     |
| 132       | Graph Neural Networks / GNN | labse                       | 2        | 0.5                 | 5                        | 33933      | 989              | 0.4263            | 0.445                           | 5                  | 2207  | -9.909     |
| 134       | Graph Neural Networks / GNN | labse                       | 2        | 0.7                 | 5                        | 33933      | 989              | 0.4263            | 0.445                           | 5                  | 2207  | -9.909     |
| 48        | Neural Networks             | snowflake_arctic_embed_l_v2 | 2        | 0.5                 | 5                        | 172536     | 4975             | 0.4281            | 0.4009                          | 12                 | 9304  | -49.72     |
| 36        | Neural Networks             | multilingual_e5_large       | 2        | 0.5                 | 5                        | 172536     | 4994             | 0.4284            | 0.3887                          | 12                 | 10538 | -49.9      |
| 38        | Neural Networks             | multilingual_e5_large       | 2        | 0.7                 | 5                        | 172536     | 5059             | 0.4232            | 0.385                           | 12                 | 10527 | -50.55     |
| 24        | Neural Networks             | labse                       | 2        | 0.5                 | 5                        | 172536     | 6000             | 0.4514            | 0.3372                          | 12                 | 11678 | -59.89     |
| 26        | Neural Networks             | labse                       | 2        | 0.7                 | 5                        | 172536     | 6000             | 0.4514            | 0.3372                          | 12                 | 11678 | -59.89     |

## 4. Inter-model Agreement

| topic_label                 | umap_dim | alignment_threshold | hdbscan_min_cluster_size | n_models | n_articles_common | fleiss_kappa_TOA_binary | majority_agreement_TOA_binary | fleiss_kappa_T_binary | majority_agreement_T_binary | fleiss_kappa_delay_multiclass | majority_agreement_delay_multiclass | selection_score |
| --------------------------- | -------- | ------------------- | ------------------------ | -------- | ----------------- | ----------------------- | ----------------------------- | --------------------- | --------------------------- | ----------------------------- | ----------------------------------- | --------------- |
| Drug Discovery              | 10       | 0.5                 | 10                       | 9        | 167125            | 0.167                   | 0.9579                        | 0.2351                | 0.7867                      | 0.1942                        | 0.6906                              | 0.3243          |
| Neural Networks             | 10       | 0.7                 | 10                       | 9        | 172536            | 0.1479                  | 0.9582                        | 0.2392                | 0.7776                      | 0.1962                        | 0.6818                              | 0.3092          |
| Graph Neural Networks / GNN | 10       | 0.5                 | 10                       | 9        | 33933             | 0.245                   | 0.9537                        | 0.2179                | 0.7954                      | 0.1953                        | 0.712                               | 0.3988          |

Interpretation:
- Majority Agreement close to 1 means that most models agree on the dominant label.
- Fleiss' kappa is stricter because it corrects for chance agreement.
- Delay agreement is expected to be lower than binary TOA agreement because delay is a finer-grained label.

## 5. Integration Delay Analysis

| topic_label                 | n_observations | mean  | p50 | p75 | p90 | p95 | max |
| --------------------------- | -------------- | ----- | --- | --- | --- | --- | --- |
| Drug Discovery              | 2562292        | 4.335 | 3   | 6   | 10  | 14  | 44  |
| Graph Neural Networks / GNN | 416816         | 2.429 | 2   | 3   | 5   | 7   | 43  |
| Neural Networks             | 2916318        | 5.042 | 3   | 7   | 12  | 16  | 44  |

Interpretation:
- P90 is the delay threshold below which 90% of integrated outlier observations are integrated.
- Because the current pipeline uses yearly windows, delays are measured in years, not days.
- For the report, percentage histograms and cumulative curves with P90 annotation are more readable than raw-count histograms.

## 6. High-agreement TOAfirst Candidates for Qualitative Validation

Using manual validation shortlist: `TOAfirst_manual_validation_shortlist.csv`.

### Drug Discovery

| topic_label    | work_id     | title                                                                            | date       | year | doi                                 | n_TOAfirst_models | n_models | share_TOAfirst_models | anticipation_years_median | TA_median | TT_median | TI_median | representative_model | selection_score | why_selected                                                                     |
| -------------- | ----------- | -------------------------------------------------------------------------------- | ---------- | ---- | ----------------------------------- | ----------------- | -------- | --------------------- | ------------------------- | --------- | --------- | --------- | -------------------- | --------------- | -------------------------------------------------------------------------------- |
| Drug Discovery | W2038012680 | A Further Presenilin 1 Mutation in the Exon 8 Cluster in Familial Alzheimer's... | 1996-09-01 | 1996 | 10.1006/neur.1996.0028              | 9                 | 9        | 1                     | 1                         | 1996      | 1997      | 1997      | all_mpnet_base_v2    | 11              | unanimous_TOAfirst; title_keyword:alzheimer; title_keyword:presenilin; title_... |
| Drug Discovery | W2082040667 | Characterization of human presenilin 1 using N‐terminal specific monoclonal a... | 1996-07-08 | 1996 | 10.1016/0014-5793(96)00608-4        | 9                 | 9        | 1                     | 1                         | 1996      | 1997      | 1997      | all_mpnet_base_v2    | 11              | unanimous_TOAfirst; title_keyword:alzheimer; title_keyword:presenilin; title_... |
| Drug Discovery | W1976582164 | Predicting Anatomical Therapeutic Chemical (ATC) Classification of Drugs by I... | 2012-04-13 | 2012 | 10.1371/journal.pone.0035254        | 8                 | 9        | 0.8889                | 3.5                       | 2012      | 2016      | 2016      | bge_m3               | 10              | high_TOAfirst_agreement; title_keyword:drug; title_keyword:classification of ... |
| Drug Discovery | W2098546816 | Incomplete penetrance of familial Alzheimer's disease in a pedigree with a no... | 1996-06-01 | 1996 | 10.1016/s0140-6736(96)90715-1       | 8                 | 9        | 0.8889                | 1                         | 1996      | 1997      | 1997      | bge_m3               | 10              | high_TOAfirst_agreement; title_keyword:alzheimer; title_keyword:presenilin; t... |
| Drug Discovery | W2029278737 | Clinically Desirable Drug Interactions                                           | 1985-04-01 | 1985 | 10.1146/annurev.pa.25.040185.000435 | 9                 | 9        | 1                     | 1                         | 1985      | 1986      | 1986      | all_mpnet_base_v2    | 9               | unanimous_TOAfirst; title_keyword:drug; title_keyword:interactions; reasonabl... |
| Drug Discovery | W4236721941 | Clinically Desirable Drug Interactions                                           | 1985-01-01 | 1985 | 10.1146/annurev.pharmtox.25.1.67    | 9                 | 9        | 1                     | 1                         | 1985      | 1986      | 1986      | all_mpnet_base_v2    | 9               | unanimous_TOAfirst; title_keyword:drug; title_keyword:interactions; reasonabl... |
| Drug Discovery | W240563272  | Peripheral cocaine-blocking agents: new medications for cocaine dependence1Th... | 1997-12-01 | 1997 | 10.1016/s0376-8716(97)00072-0       | 8                 | 9        | 0.8889                | 10.5                      | 1997      | 2008      | 2008      | all_mpnet_base_v2    | 8               | high_TOAfirst_agreement; title_keyword:drug; title_keyword:cocaine; title_key... |
| Drug Discovery | W1986731623 | Alzheimer's disease: Implications of genetic studies                             | 1994-01-01 | 1994 | 10.1016/0197-4580(94)90192-9        | 9                 | 9        | 1                     | 3                         | 1994      | 1997      | 1997      | all_mpnet_base_v2    | 7               | unanimous_TOAfirst; title_keyword:alzheimer; reasonable_anticipation_1_to_6_y... |
| Drug Discovery | W4245815837 | Pharmacokinetics of PCBs                                                         | 1984-01-01 | 1984 | 10.1146/annurev.pharmtox.24.1.85    | 9                 | 9        | 1                     | 2                         | 1984      | 1986      | 1986      | all_mpnet_base_v2    | 7               | unanimous_TOAfirst; title_keyword:pharmaco; reasonable_anticipation_1_to_6_years |
| Drug Discovery | W2084267598 | Concept-Based Semi-Automatic Classification of Drugs                             | 2009-08-10 | 2009 | 10.1021/ci9000844                   | 8                 | 9        | 0.8889                | 6.5                       | 2009      | 2016      | 2016      | bge_m3               | 6               | high_TOAfirst_agreement; title_keyword:drug; title_keyword:classification of ... |
| Drug Discovery | W2099403081 | Advances in Ocular Pharmacology                                                  | 1980-04-01 | 1980 | 10.1146/annurev.pa.20.040180.002215 | 8                 | 9        | 0.8889                | 6                         | 1980      | 1986      | 1986      | all_mpnet_base_v2    | 6               | high_TOAfirst_agreement; title_keyword:pharmaco; reasonable_anticipation_1_to... |
| Drug Discovery | W2043194007 | Receptor Adaptations to Centrally Acting Drugs                                   | 1981-04-01 | 1981 | 10.1146/annurev.pa.21.040181.002041 | 8                 | 9        | 0.8889                | 5                         | 1981      | 1986      | 1986      | all_mpnet_base_v2    | 6               | high_TOAfirst_agreement; title_keyword:drug; reasonable_anticipation_1_to_6_y... |

### Graph Neural Networks / GNN

| topic_label                 | work_id     | title                                                                            | date       | year | doi                          | n_TOAfirst_models | n_models | share_TOAfirst_models | anticipation_years_median | TA_median | TT_median | TI_median | representative_model | selection_score | why_selected                                                                     |
| --------------------------- | ----------- | -------------------------------------------------------------------------------- | ---------- | ---- | ---------------------------- | ----------------- | -------- | --------------------- | ------------------------- | --------- | --------- | --------- | -------------------- | --------------- | -------------------------------------------------------------------------------- |
| Graph Neural Networks / GNN | W2404337210 | Deriving an Effective Hypergraph Model for Point of Interest Recommendation      | 2015-01-01 | 2015 | 10.1007/978-3-319-25159-2_71 | 9                 | 9        | 1                     | 3                         | 2015      | 2018      | 2018      | all_mpnet_base_v2    | 11              | unanimous_TOAfirst; title_keyword:graph; title_keyword:hypergraph; title_keyw... |
| Graph Neural Networks / GNN | W2565412869 | Graph-Based Metric Embedding for Next POI Recommendation                         | 2016-01-01 | 2016 | 10.1007/978-3-319-48743-4_17 | 9                 | 9        | 1                     | 2                         | 2016      | 2018      | 2018      | all_mpnet_base_v2    | 11              | unanimous_TOAfirst; title_keyword:graph; title_keyword:recommendation; title_... |
| Graph Neural Networks / GNN | W1512538053 | A MRF Based Random Graph Modelling the Human Cortical Topography                 | 1995-01-01 | 1995 | 10.1007/978-3-540-49197-2_20 | 9                 | 9        | 1                     | 6                         | 1995      | 2001      | 2001      | all_mpnet_base_v2    | 9               | unanimous_TOAfirst; title_keyword:graph; title_keyword:random graph; reasonab... |
| Graph Neural Networks / GNN | W2138101053 | Cold-start news recommendation with domain-dependent browse graph                | 2014-10-06 | 2014 | 10.1145/2645710.2645726      | 9                 | 9        | 1                     | 5                         | 2014      | 2019      | 2019      | all_mpnet_base_v2    | 9               | unanimous_TOAfirst; title_keyword:graph; title_keyword:recommendation; reason... |
| Graph Neural Networks / GNN | W1488211288 | Efficient attributed graph matching and its application to image analysis        | 1995-01-01 | 1995 | 10.1007/3-540-60298-4_235    | 9                 | 9        | 1                     | 2                         | 1995      | 1997      | 1997      | all_mpnet_base_v2    | 9               | unanimous_TOAfirst; title_keyword:graph; title_keyword:matching; reasonable_a... |
| Graph Neural Networks / GNN | W2093152516 | A subgraph isomorphism algorithm using resolution                                | 1981-01-01 | 1981 | 10.1016/0031-3203(81)90093-5 | 9                 | 9        | 1                     | 16                        | 1981      | 1997      | 1997      | all_mpnet_base_v2    | 8               | unanimous_TOAfirst; title_keyword:graph; title_keyword:subgraph; title_keywor... |
| Graph Neural Networks / GNN | W2045527716 | Subgraph error-correcting isomorphisms for syntactic pattern recognition         | 1983-01-01 | 1983 | 10.1109/tsmc.1983.6313029    | 9                 | 9        | 1                     | 14                        | 1983      | 1997      | 1997      | all_mpnet_base_v2    | 8               | unanimous_TOAfirst; title_keyword:graph; title_keyword:subgraph; title_keywor... |
| Graph Neural Networks / GNN | W2546499891 | Travel Attractions Recommendation with Knowledge Graphs                          | 2016-01-01 | 2016 | 10.1007/978-3-319-49004-5_27 | 8                 | 9        | 0.8889                | 5                         | 2016      | 2021      | 2021      | all_mpnet_base_v2    | 8               | high_TOAfirst_agreement; title_keyword:graph; title_keyword:recommendation; r... |
| Graph Neural Networks / GNN | W2892473650 | Tourist Attraction Recommendation Based on Knowledge Graph                       | 2018-01-01 | 2018 | 10.1007/978-3-030-00828-4_9  | 8                 | 9        | 0.8889                | 3                         | 2018      | 2021      | 2021      | bge_m3               | 8               | high_TOAfirst_agreement; title_keyword:graph; title_keyword:recommendation; r... |
| Graph Neural Networks / GNN | W3035287707 | Multi-behavior Recommendation with Graph Convolutional Networks                  | 2020-07-25 | 2020 | 10.1145/3397271.3401072      | 8                 | 9        | 0.8889                | 1                         | 2020      | 2021      | 2021      | all_mpnet_base_v2    | 8               | high_TOAfirst_agreement; title_keyword:graph; title_keyword:recommendation; r... |
| Graph Neural Networks / GNN | W1971105294 | Entropy and Distance of Random Graphs with Application to Structural Pattern ... | 1985-09-01 | 1985 | 10.1109/tpami.1985.4767707   | 9                 | 9        | 1                     | 12                        | 1985      | 1997      | 1997      | all_mpnet_base_v2    | 7               | unanimous_TOAfirst; title_keyword:graph; title_keyword:random graph              |
| Graph Neural Networks / GNN | W2013955429 | Modeling and broadening temporal user interest in personalized news recommend... | 2014-06-01 | 2014 | 10.1016/j.eswa.2013.11.020   | 9                 | 9        | 1                     | 5                         | 2014      | 2019      | 2019      | all_mpnet_base_v2    | 7               | unanimous_TOAfirst; title_keyword:recommendation; reasonable_anticipation_1_t... |

### Neural Networks

| topic_label     | work_id     | title                                                                            | date       | year | doi                          | n_TOAfirst_models | n_models | share_TOAfirst_models | anticipation_years_median | TA_median | TT_median | TI_median | representative_model | selection_score | why_selected                                                                     |
| --------------- | ----------- | -------------------------------------------------------------------------------- | ---------- | ---- | ---------------------------- | ----------------- | -------- | --------------------- | ------------------------- | --------- | --------- | --------- | -------------------- | --------------- | -------------------------------------------------------------------------------- |
| Neural Networks | W2120224355 | Economic prediction using neural networks: the case of IBM daily stock returns   | 1988-01-01 | 1988 | 10.1109/icnn.1988.23959      | 9                 | 9        | 1                     | 3                         | 1988      | 1991      | 1991      | all_mpnet_base_v2    | 13              | unanimous_TOAfirst; title_keyword:neural; title_keyword:network; title_keywor... |
| Neural Networks | W1983220355 | Stock market prediction system with modular neural networks                      | 1990-01-01 | 1990 | 10.1109/ijcnn.1990.137535    | 9                 | 9        | 1                     | 1                         | 1990      | 1991      | 1991      | all_mpnet_base_v2    | 13              | unanimous_TOAfirst; title_keyword:neural; title_keyword:network; title_keywor... |
| Neural Networks | W2068805783 | Stock price prediction using neural networks: A project report                   | 1990-06-01 | 1990 | 10.1016/0925-2312(90)90013-h | 9                 | 9        | 1                     | 1                         | 1990      | 1991      | 1991      | all_mpnet_base_v2    | 13              | unanimous_TOAfirst; title_keyword:neural; title_keyword:network; title_keywor... |
| Neural Networks | W2408295598 | Ensemble Neural Networks with Fuzzy Integration for Complex Time Series Predi... | 2009-01-01 | 2009 | 10.1007/978-3-642-04516-5_9  | 8                 | 9        | 0.8889                | 5                         | 2009      | 2014      | 2014      | all_mpnet_base_v2    | 10              | high_TOAfirst_agreement; title_keyword:neural; title_keyword:network; title_k... |
| Neural Networks | W4302797047 | Ensemble Neural Networks with Fuzzy Integration for Complex Time Series Predi... | 2009-01-01 | 2009 | 10.1115/1.802953.paper66     | 8                 | 9        | 0.8889                | 5                         | 2009      | 2014      | 2014      | all_mpnet_base_v2    | 10              | high_TOAfirst_agreement; title_keyword:neural; title_keyword:network; title_k... |
| Neural Networks | W2097087715 | Ensemble neural networks with fuzzy logic integration for complex time series... | 2010-01-01 | 2010 | 10.1504/ijiei.2010.033531    | 8                 | 9        | 0.8889                | 4                         | 2010      | 2014      | 2014      | all_mpnet_base_v2    | 10              | high_TOAfirst_agreement; title_keyword:neural; title_keyword:network; title_k... |
| Neural Networks | W2144931087 | Genetic optimization of ensemble neural networks for complex time series pred... | 2011-07-01 | 2011 | 10.1109/ijcnn.2011.6033222   | 8                 | 9        | 0.8889                | 3                         | 2011      | 2014      | 2014      | all_mpnet_base_v2    | 10              | high_TOAfirst_agreement; title_keyword:neural; title_keyword:network; title_k... |
| Neural Networks | W2119777970 | Stock price pattern recognition-a recurrent neural network approach              | 1990-01-01 | 1990 | 10.1109/ijcnn.1990.137572    | 8                 | 9        | 0.8889                | 1                         | 1990      | 1991      | 1991      | bge_m3               | 10              | high_TOAfirst_agreement; title_keyword:neural; title_keyword:network; title_k... |
| Neural Networks | W4250621041 | ART 2: self-organization of stable category recognition codes for analog inpu... | 1987-12-01 | 1987 | 10.1364/ao.26.004919         | 9                 | 9        | 1                     | 4                         | 1987      | 1991      | 1991      | all_mpnet_base_v2    | 9               | unanimous_TOAfirst; title_keyword:self-organization; title_keyword:art 2; rea... |
| Neural Networks | W2025590911 | Suspended sediment estimation using neuro-fuzzy and neural network approaches... | 2005-08-01 | 2005 | 10.1623/hysj.2005.50.4.683   | 8                 | 9        | 0.8889                | 5.5                       | 2005      | 2010      | 2010      | all_mpnet_base_v2    | 8               | high_TOAfirst_agreement; title_keyword:neural; title_keyword:network; reasona... |
| Neural Networks | W1493120936 | Dynamics of Incremental Learning by VSF-Network                                  | 2009-01-01 | 2009 | 10.1007/978-3-642-04274-4_71 | 8                 | 9        | 0.8889                | 4                         | 2009      | 2013      | 2013      | bge_m3               | 8               | high_TOAfirst_agreement; title_keyword:network; title_keyword:learning; reaso... |
| Neural Networks | W2046716842 | Temporal-winner-take-all networks for arbitrary selection in connectionist an... | 1989-01-01 | 1989 | 10.1109/ijcnn.1989.118398    | 8                 | 9        | 0.8889                | 4                         | 1989      | 1993      | 1993      | all_mpnet_base_v2    | 8               | high_TOAfirst_agreement; title_keyword:neural; title_keyword:network; reasona... |

## 7. Preliminary Scientific Interpretation

Current evidence supports the methodological pipeline, but the main hypothesis requires qualitative validation.

Main hypothesis:

> Some articles initially classified as outliers can anticipate the emergence of a later coherent topic.

What is already supported quantitatively:
- TOAfirst and TOAlate cases exist across the three topics.
- Some TOAfirst candidates have high inter-model agreement.
- Integration delays show that some outliers integrate after several years.
- Inter-model agreement can be used as a confidence filter for weak-signal candidates.

What still needs manual validation:
- Check whether selected TOAfirst articles truly introduce the same concept, method, application, or research direction that later appears as a topic.
- Compare the early article content with the later documents forming the topic at TT.
- Classify each case as `true anticipatory signal`, `ambiguous weak signal`, or `false positive`.

## 8. Recommended Modifications to the Report

Priority modifications:
1. Replace raw-count integration-delay histograms with percentage plots and cumulative curves emphasizing P90.
2. Clarify that `parameter settings` on inter-model plots correspond to `(UMAP dim, alignment threshold, HDBSCAN min_cluster_size)`.
3. Add one table explaining the mapping from setting index to actual parameters.
4. Add a qualitative validation section with 2-3 TOAfirst examples per topic.
5. Mention explicitly that counts pooled over all configurations are observations, not unique articles.
6. Use inter-model agreement as a confidence criterion, not as final proof.
7. Avoid over-interpreting suspicious TOAfirst candidates with generic or off-topic titles.

## 9. Do We Need More Runs?

### Short answer

No additional full grid run is needed immediately.

### Why

- The full planned grid is complete: 324/324 configurations.
- The results already cover 3 topics, 9 embedding models, 3 UMAP dimensions, 2 alignment thresholds, and 2 HDBSCAN min cluster sizes.
- The next bottleneck is not computation, but qualitative validation of the TOAfirst candidates.

### When extra runs might be useful

Run additional experiments only if one of these happens:
1. Too many high-agreement TOAfirst candidates are false positives after manual validation.
2. The yearly granularity is too coarse to support the temporal interpretation.
3. The supervisor asks for stronger robustness tests.
4. A topic needs a more precise case-study analysis.

### Possible targeted extra runs

If needed, do not run a new full grid. Prefer targeted runs:
- Monthly windows for one topic and 2-3 best models only.
- Best configurations only, but with more alignment thresholds such as 0.3, 0.4, 0.6.
- Test one alternative clustering algorithm such as OPTICS on a reduced subset.
- Restrict qualitative validation to high-confidence TOAfirst candidates validated by at least 7/9 or 8/9 models.

## 10. Important Output Files

- `outputs/reports/topic_modeling_all_runs_summary.csv`
- `outputs/reports/topic_modeling_best_configs.csv`
- `outputs/reports/topic_modeling_markdown_summary.md`
- `outputs/reports/inter_model_agreement_summary.csv`
- `outputs/reports/inter_model_agreement_best_settings_by_topic.csv`
- `outputs/reports/high_agreement_TOAfirst_candidates.csv`
- `outputs/reports/TOAfirst_manual_validation_shortlist.csv`
- `outputs/figures/png/`
- `outputs/figures/pdf/`
- `outputs/figures/data/`

## 11. Next Actions

Recommended immediate plan:
1. Select 2-3 TOAfirst candidates per topic.
2. For each candidate, inspect title, abstract/text, date, and later topic members.
3. Write a small case-study paragraph for each validated example.
4. Update the report with qualitative validation results.
5. Discuss with the supervisor whether yearly granularity is acceptable or if targeted monthly runs are needed.
