# High-agreement TOAfirst qualitative validation pack

This file lists articles classified as `TOAfirst` by a high number of embedding models. These are candidates for manual validation of the hypothesis that some outlier articles anticipate the emergence of later topics.


# Drug Discovery
Selected setting: UMAP=10, alignment=0.5, HDBSCAN min_cluster_size=10. High agreement threshold: TOAfirst by at least 7/9 models.

## Candidate 1: Alzheimer's disease: Implications of genetic studies
- work_id: `W1986731623`
- date/year: 1994-01-01 / 1994
- DOI: 10.1016/0197-4580(94)90192-9
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 3.0 years
- Median TA / TT / TI: 1994.0 / 1997.0 / 1997.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> Alzheimer's disease: Implications of genetic studies Nearly all of the presenilin-1 (PSEN-1) mutations are missense mutations leading to Alzheimer's disease (AD). The role of the mutation E318G (a substitution of glutamic acid to glycine) in the PSEN-1 is controversial. It has been found both in AD patients and in non-demented control individuals. Using the polymerase chain reaction and the restriction fragment length polymorphism method, we screened for E318G mutation in a total of 16 familial (FAD) cases, in 64 sporadic neuropathologically confirmed AD cases and in 270 non-demented controls including 35 neuropathologically confirmed individuals. We detected the E318G mutation in four FAD cases, seven sporadic AD cases and 10 control individuals with highly varying onset-ages. Odds rations for carrying the mutation were 7.6 and 3 in FAD and sporadic AD cases, respectively. Our results suggest that this mutation could be a risk factor in the Finnish FAD and sporadic AD population. It may be in linkage disequilibrium with a pathogenic change somewhere else in the PSEN-1 gene or in close proximity to the PSEN-1 gene.

**Articles that later form/stabilize the same representative topic**

- [1997] Assignment of Alzheimer's presenilin-2 (PS-2) gene to 1q42.1 by fluorescence in situ hybridization (TOAfirst)
- [1997] Early-onset Alzheimer's disease with a presenilin-1 mutation at the site corresponding to the volga German presenilin-2 mutation (TOAfirst)
- [1997] A novel pathogenic mutation (Leu262Phe) found in the presenilin 1 gene in early-onset Alzheimer's disease (TOAfirst)
- [1998] Missense mutation in exon 11 (codon 378) of the presenilin-1 gene in a French family with early-onset Alzheimer's disease and transmission study by mismatch enhanced allele specific amplification (Tfirst)
- [1998] Missense mutation in exon 11 (codon 378) of the presenilin‐1 gene in a French family with early‐onset Alzheimer's disease and transmission study by mismatch enhanced allele specific amplification (Tfirst)
- [1998] Presenilin 1 Met146Leu variant due to an A&amp;T transversion in an early‐onset familial Alzheimer's disease pedigree from Argentina (Tfirst)
- [1999] Pathogenic presenilin 1 mutations (P436S &amp; I143F) in early-onset Alzheimer's disease in the UK (Tlate)
- [1999] A Pedigree With a Novel Presenilin 1 Mutation at a Residue That Is Not Conserved in Presenilin 2 (Tlate)
- [1999] Early-onset Alzheimerʼs disease caused by a novel mutation at codon 219 of the presenilin-1 gene (Tlate)
- [1999] Proteolytic processing of presenilin-1 in human lymphoblasts is not affected by the presence of the I143T and G384A mutations (Tlate)
- [2001] Detection of the presenilin 1 gene mutation (M139T) in early-onset familial Alzheimer disease in Spain (Tlate)
- [2001] Quantitative Analysis of Presenilin‐1 mRNA Expression in Sporadic Alzheimer's Disease Brain (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 2: Pharmacokinetics of PCBs
- work_id: `W4245815837`
- date/year: 1984-01-01 / 1984
- DOI: 10.1146/annurev.pharmtox.24.1.85
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 2.0 years
- Median TA / TT / TI: 1984.0 / 1986.0 / 1986.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> Pharmacokinetics of PCBs Due to the massive data sets available for drug candidates, modern drug discovery has advanced to the big data era. Central to this shift is the development of artificial intelligence approaches to implementing innovative modeling based on the dynamic, ...Read More

**Articles that later form/stabilize the same representative topic**

- [2014] Prediction of Pharmacokinetic Parameters Using a Genetic Algorithm Combined with an Artificial Neural Network for a Series of Alkaloid Drugs (TOAlate)
- [2014] Modeling the drugs’ passive transfer in the body based on their chromatographic behavior (TOAlate)
- [2018] Predicting Fraction Unbound in Human Plasma from Chemical Structure: Improved Accuracy in the Low Value Ranges (TOAlate)
- [2019] In Silico Prediction of Human Intravenous Pharmacokinetic Parameters with Improved Accuracy (TOAlate)
- [2020] Application of a Backpropagation Artificial Neural Network in Predicting Plasma Concentration and Pharmacokinetic Parameters of Oral Single‐Dose Rosuvastatin in Healthy Subjects (TOAlate)
- [2020] Direct Comparison of Total Clearance Prediction: Computational Machine Learning Model versus Bottom-Up Approach Using In Vitro Assay (TOAlate)
- [2021] Prediction of Oral Pharmacokinetics Using a Combination of In Silico Descriptors and In Vitro ADME Properties (TOAlate)
- [2022] Construction of a prediction model for drug removal rate in hemodialysis based on chemical structures (TODlate)
- [2022] Predicting Total Drug Clearance and Volumes of Distribution Using the Machine Learning-Mediated Multimodal Method through the Imputation of Various Nonclinical Data (TODlate)
- [2023] Prediction of Compound Plasma Concentration–Time Profiles in Mice Using Random Forest (Tlate)
- [2023] The Comparison of Machine Learning and Mechanistic In Vitro–In Vivo Extrapolation Models for the Prediction of Human Intrinsic Clearance (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 3: Clinically Desirable Drug Interactions
- work_id: `W2029278737`
- date/year: 1985-04-01 / 1985
- DOI: 10.1146/annurev.pa.25.040185.000435
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 1.0 years
- Median TA / TT / TI: 1985.0 / 1986.0 / 1986.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> Clinically Desirable Drug Interactions Due to the massive data sets available for drug candidates, modern drug discovery has advanced to the big data era. Central to this shift is the development of artificial intelligence approaches to implementing innovative modeling based on the dynamic, ...Read More

**Articles that later form/stabilize the same representative topic**

- [1987] Review of Reviews (TOAfirst)
- [1988] Pharmacologic Modulation Of Erythropoietin Production (Tfirst)
- [1989] The Pharmacological Treatment of Dyslipidemia (Tlate)
- [1989] Bernard B. Brodie and the Rise of Chemical Pharmacology (Tlate)
- [1990] ChemInform Abstract: Application of Artificial Intelligence in Drug Design (Tlate)
- [1991] Bradykinin Antagonists (Tlate)
- [1991] Automated scientific discovery (Tlate)
- [1995] Targets for Antiinflammatory Drugs (Tlate)
- [2006] Incorporating Prior Knowledge into Q-Learning for Drug Delivery Individualization (Tlate)
- [2012] Intelligent Systems and the Systematization of Pharmacological Knowledge: Application of the In Vitro Retina Model (Tlate)
- [2013] Multi-Agent, Multi-Case-Based Reasoning (Tlate)
- [2013] Overview of Artificial Intelligence (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 4: A Further Presenilin 1 Mutation in the Exon 8 Cluster in Familial Alzheimer's Disease
- work_id: `W2038012680`
- date/year: 1996-09-01 / 1996
- DOI: 10.1006/neur.1996.0028
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 1.0 years
- Median TA / TT / TI: 1996.0 / 1997.0 / 1997.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> A Further Presenilin 1 Mutation in the Exon 8 Cluster in Familial Alzheimer's Disease Recent studies suggest that mutations in the presenilin 1 gene, which encodes a polypeptide predicted to be a multispanning membrane protein, are responsible for the majority of cases of early onset, autosomal dominant Alzheimer's disease. Here we describe a further mutation in the presenilin 1 gene (R269G) in a family with early onset Alzheimer's disease. This mutation is in exon 8 which appears to be a favoured region for pathogenic mutations. In the presenilin protein the region coded for by this exon is likely to comprise a domain located on the membrane surface. We discuss the likely effects of the exon 8 mutations on the structure of the exon and in the pathogenesis of the disease.

**Articles that later form/stabilize the same representative topic**

- [1997] Assignment of Alzheimer's presenilin-2 (PS-2) gene to 1q42.1 by fluorescence in situ hybridization (TOAfirst)
- [1997] Early-onset Alzheimer's disease with a presenilin-1 mutation at the site corresponding to the volga German presenilin-2 mutation (TOAfirst)
- [1997] A novel pathogenic mutation (Leu262Phe) found in the presenilin 1 gene in early-onset Alzheimer's disease (TOAfirst)
- [1998] Missense mutation in exon 11 (codon 378) of the presenilin-1 gene in a French family with early-onset Alzheimer's disease and transmission study by mismatch enhanced allele specific amplification (Tfirst)
- [1998] Missense mutation in exon 11 (codon 378) of the presenilin‐1 gene in a French family with early‐onset Alzheimer's disease and transmission study by mismatch enhanced allele specific amplification (Tfirst)
- [1998] Presenilin 1 Met146Leu variant due to an A&amp;T transversion in an early‐onset familial Alzheimer's disease pedigree from Argentina (Tfirst)
- [1999] Pathogenic presenilin 1 mutations (P436S &amp; I143F) in early-onset Alzheimer's disease in the UK (Tlate)
- [1999] A Pedigree With a Novel Presenilin 1 Mutation at a Residue That Is Not Conserved in Presenilin 2 (Tlate)
- [1999] Early-onset Alzheimerʼs disease caused by a novel mutation at codon 219 of the presenilin-1 gene (Tlate)
- [1999] Proteolytic processing of presenilin-1 in human lymphoblasts is not affected by the presence of the I143T and G384A mutations (Tlate)
- [2001] Detection of the presenilin 1 gene mutation (M139T) in early-onset familial Alzheimer disease in Spain (Tlate)
- [2001] Quantitative Analysis of Presenilin‐1 mRNA Expression in Sporadic Alzheimer's Disease Brain (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 5: Characterization of human presenilin 1 using N‐terminal specific monoclonal antibodies: Evidence that Alzheimer mutations affect proteolytic processing
- work_id: `W2082040667`
- date/year: 1996-07-08 / 1996
- DOI: 10.1016/0014-5793(96)00608-4
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 1.0 years
- Median TA / TT / TI: 1996.0 / 1997.0 / 1997.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> Characterization of human presenilin 1 using N‐terminal specific monoclonal antibodies: Evidence that Alzheimer mutations affect proteolytic processing The majority of cases of early-onset familial Alzheimer disease are caused by mutations in the recently identified presenilin 1 (PS1) gene, located on chromosome 14. PS1, a 467 amino acid protein, is predicted to be an integral membrane protein containing seven putative transmembrane domains and a large hydrophilic loop between the sixth and seventh membrane-spanning domain. We produced 7 monoclonal antibodies that react with 3 non-overlapping epitopes on the N-terminal hydrophilic tail of PS1. The monoclonal antibodies can detect the full-size PS1 at Mr 47000 and a more abundant Mr 28000 product in membrane extracts from human brain and human cell lines. PC12 cells transiently transfected with PS1 constructs containing two different Alzheimer mutations fail to generate the 28 kDa degradation product in contrast to PC12 cells transfected with wild-type PS1. Our results indicate that missense mutations in this form of familial Alzheimer disease may act via a mechanism of impaired proteolytic processing of PS1.

**Articles that later form/stabilize the same representative topic**

- [1997] Assignment of Alzheimer's presenilin-2 (PS-2) gene to 1q42.1 by fluorescence in situ hybridization (TOAfirst)
- [1997] Early-onset Alzheimer's disease with a presenilin-1 mutation at the site corresponding to the volga German presenilin-2 mutation (TOAfirst)
- [1997] A novel pathogenic mutation (Leu262Phe) found in the presenilin 1 gene in early-onset Alzheimer's disease (TOAfirst)
- [1998] Missense mutation in exon 11 (codon 378) of the presenilin-1 gene in a French family with early-onset Alzheimer's disease and transmission study by mismatch enhanced allele specific amplification (Tfirst)
- [1998] Missense mutation in exon 11 (codon 378) of the presenilin‐1 gene in a French family with early‐onset Alzheimer's disease and transmission study by mismatch enhanced allele specific amplification (Tfirst)
- [1998] Presenilin 1 Met146Leu variant due to an A&amp;T transversion in an early‐onset familial Alzheimer's disease pedigree from Argentina (Tfirst)
- [1999] Pathogenic presenilin 1 mutations (P436S &amp; I143F) in early-onset Alzheimer's disease in the UK (Tlate)
- [1999] A Pedigree With a Novel Presenilin 1 Mutation at a Residue That Is Not Conserved in Presenilin 2 (Tlate)
- [1999] Early-onset Alzheimerʼs disease caused by a novel mutation at codon 219 of the presenilin-1 gene (Tlate)
- [1999] Proteolytic processing of presenilin-1 in human lymphoblasts is not affected by the presence of the I143T and G384A mutations (Tlate)
- [2001] Detection of the presenilin 1 gene mutation (M139T) in early-onset familial Alzheimer disease in Spain (Tlate)
- [2001] Quantitative Analysis of Presenilin‐1 mRNA Expression in Sporadic Alzheimer's Disease Brain (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 6: Clinically Desirable Drug Interactions
- work_id: `W4236721941`
- date/year: 1985-01-01 / 1985
- DOI: 10.1146/annurev.pharmtox.25.1.67
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 1.0 years
- Median TA / TT / TI: 1985.0 / 1986.0 / 1986.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> Clinically Desirable Drug Interactions Due to the massive data sets available for drug candidates, modern drug discovery has advanced to the big data era. Central to this shift is the development of artificial intelligence approaches to implementing innovative modeling based on the dynamic, ...Read More

**Articles that later form/stabilize the same representative topic**

- [1987] Review of Reviews (TOAfirst)
- [1988] Pharmacologic Modulation Of Erythropoietin Production (Tfirst)
- [1989] The Pharmacological Treatment of Dyslipidemia (Tlate)
- [1989] Bernard B. Brodie and the Rise of Chemical Pharmacology (Tlate)
- [1990] ChemInform Abstract: Application of Artificial Intelligence in Drug Design (Tlate)
- [1991] Bradykinin Antagonists (Tlate)
- [1991] Automated scientific discovery (Tlate)
- [1995] Targets for Antiinflammatory Drugs (Tlate)
- [2006] Incorporating Prior Knowledge into Q-Learning for Drug Delivery Individualization (Tlate)
- [2012] Intelligent Systems and the Systematization of Pharmacological Knowledge: Application of the In Vitro Retina Model (Tlate)
- [2013] Multi-Agent, Multi-Case-Based Reasoning (Tlate)
- [2013] Overview of Artificial Intelligence (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 7: Revised GMDH-type neural networks with a feedback loop and their application to the medical image recognition
- work_id: `W1561786537`
- date/year: 2002-01-01 / 2002
- DOI: 10.1109/iconip.2002.1201898
- Agreement: 8/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 11.0 years
- Median TA / TT / TI: 2002.0 / 2013.0 / 2013.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 8, 'TODlate': 1}`

**Article excerpt**

> Revised GMDH-type neural networks with a feedback loop and their application to the medical image recognition In this paper, radial basis function networks are identified by using the revised GMDH (Group Method of Data Handling)-type neural network algorithm With a feedback loop and the identified neural networks are applied to medical image recognition of the brain. The GMDH-type neural networks can automatically organize themselves by using a heuristic self-organization method. The useful input variables, the number of the hidden layers, the number of the neurons in the hidden layers and optimum architectures of the neurons in the hidden layers are automatically selected so as to minimize an error criterion defined as Akaike's information criterion (AIC). The GMDH-type neural networks with a feedback loop can identify the complex nonlinear system very accurately by using the feedback loop calculations. In this paper, the revised GMDH-type neural networks with a feedback loop are applied to the medical image recognition of the brain and it is shown that this neural network algorithm is very useful in the medical image recognition of the brain.

**Articles that later form/stabilize the same representative topic**

- [2014] From systems biology to systems chemistry: metabolomic procedures enable insight into complex chemical reaction networks in water (TODlate)
- [2015] Additional file 1 of A new network representation of the metabolism to detect chemical transformation modules (TODlate)
- [2015] Metabolome-scale <i>de novo</i> pathway reconstruction using regioisomer-sensitive graph alignments (TODlate)
- [2015] FogLight: an efficient matrix-based approach to construct metabolic pathways by search space reduction (Tlate)
- [2016] Explorations into Chemical Reactions and Biochemical Pathways (TODlate)
- [2016] Simultaneous prediction of enzyme orthologs from chemical transformation patterns for <i>de novo</i> metabolic pathway reconstruction (Tlate)
- [2017] minval: An R package for MINimal VALidation of Stoichiometric Reactions (Tlate)
- [2017] A Method for Finding Metabolic Pathways Using Atomic Group Tracking (Tlate)
- [2017] SSER: Species specific essential reactions database (Tlate)
- [2018] Presentation on shortest path calculations for two data sets from Metabolights repository. (TODlate)
- [2018] Temperature-Dependent Estimation of Gibbs Energies Using an Updated Group-Contribution Method (Tlate)
- [2018] Estimating Metabolic Equilibrium Constants: Progress and Future Challenges (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 8: Kinetics of catalyzed tritium oxidation in air at ambient temperature
- work_id: `W1997377500`
- date/year: 1980-08-01 / 1980
- DOI: 10.1016/0020-708x(80)90272-0
- Agreement: 8/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 11.0 years
- Median TA / TT / TI: 1980.0 / 1991.0 / 1991.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 8, 'Tfirst': 1}`

**Article excerpt**

> Kinetics of catalyzed tritium oxidation in air at ambient temperature The current health concern to the entire world is the chronic respiratory disease caused by coronavirus 2 (COVID-19). A specific treatment or proper therapy is still lacking, and the investigations from across the world for proper drug/vaccine development towards disease control are in progress. The Coronavirus replication takes place by the conversion of the polypeptide into functional protein and this occurs due to the key enzyme Main protease (Mpro). Therefore, identification of natural and effective Mpro inhibitors could be a safe and promising approach for COVID-19 control.The present in silico study evaluates the effect of bioactive compounds found in Eucalyptus and Corymbia species essential oil on Mpro by docking. Molecular docking of the major seven compounds of essential oil (citronellol, alpha-terpineol, eucalyptol, d-limonene, 3-carene, o-cymene, and alpha-pinene) with Mpro was studied by AutoDock 4.2, and the properties were analysed by PreADMET and Biovia Discovery Studio visualizer.The calculated parameters such as binding energy, hydrophobic interactions, and hydrogen bond interactions of 6LU7 (Mp...

**Articles that later form/stabilize the same representative topic**

- [2022] Disposition of Nirmatrelvir, an Orally Bioavailable Inhibitor of SARS-CoV-2 3C-Like Protease, across Animals and Humans (TODlate)
- [2022] Paxlovid: Mechanism of Action, Synthesis, and In Silico Study (TODlate)
- [2022] Development and patent synthesis of nirmatrelvir – the main component of the first oral drug against SARS-CoV-2 Paxlovid (TODlate)
- [2022] The history, mechanism, and perspectives of nirmatrelvir (PF-07321332): an orally bioavailable main protease inhibitor used in combination with ritonavir to reduce COVID-19-related hospitalizations (TODlate)
- [2022] Safety, Tolerability, and Pharmacokinetics of Intravenous Doses of PF‐07304814, a Phosphate Prodrug Protease Inhibitor for the Treatment of SARS‐CoV‐2, in Healthy Adult Participants (TODlate)
- [2022] A sustainable synthesis of the SARS-CoV-2 Mpro inhibitor nirmatrelvir, the active ingredient in Paxlovid (TODlate)
- [2022] Total synthesis of antiviral drug, nirmatrelvir (PF-07321332) (TODlate)
- [2023] Synthesis and crystal characteristics of nirmatrelvir (Tlate)
- [2023] Synthesis of optically active SARS-CoV-2 Mpro inhibitor drug nirmatrelvir (Paxlovid): an approved treatment of COVID-19 (Tlate)
- [2023] In vitro metabolic characterization of the SARS-CoV-2 papain-like protease inhibitors GRL0617 and HY-17542 (Tlate)
- [2023] Advances and challenges in using nirmatrelvir and its derivatives against SARS-CoV-2 infection (TODlate)
- [2023] Development of the Commercial Manufacturing Process for Nirmatrelvir in 17 Months (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 9: Medical image recognition by using logistic GMDH-type neural networks
- work_id: `W2117014822`
- date/year: 2002-11-13 / 2002
- DOI: 10.1109/sice.2001.977843
- Agreement: 8/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 11.0 years
- Median TA / TT / TI: 2002.0 / 2013.0 / 2013.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 8, 'TODlate': 1}`

**Article excerpt**

> Medical image recognition by using logistic GMDH-type neural networks In this study, the logistic GMDH-type neural networks are applied to the medical image recognition. This neural network algorithm is based on the conventional GMDH-type neural networks that can automatically organize neural network architecture by using the heuristic self-organization method. In the logistic GMDH-type neural networks, a lot of complex nonlinear combinations of the input variables fitting the complexity of the nonlinear system are generated and only useful combinations of the input variables are selected for organizing the neural network architecture. Therefore, the neural networks organized by the logistic GMDH-type neural networks have good generalization ability even if the characteristic of the nonlinear system is very complex. In this study, the logistic GMDH-type neural networks are applied to the medical image recognition and it is shown that the logistic GMDH-type neural networks are accurate and useful method for the medical image recognition.

**Articles that later form/stabilize the same representative topic**

- [2014] From systems biology to systems chemistry: metabolomic procedures enable insight into complex chemical reaction networks in water (TODlate)
- [2015] Additional file 1 of A new network representation of the metabolism to detect chemical transformation modules (TODlate)
- [2015] Metabolome-scale <i>de novo</i> pathway reconstruction using regioisomer-sensitive graph alignments (TODlate)
- [2015] FogLight: an efficient matrix-based approach to construct metabolic pathways by search space reduction (Tlate)
- [2016] Explorations into Chemical Reactions and Biochemical Pathways (TODlate)
- [2016] Simultaneous prediction of enzyme orthologs from chemical transformation patterns for <i>de novo</i> metabolic pathway reconstruction (Tlate)
- [2017] minval: An R package for MINimal VALidation of Stoichiometric Reactions (Tlate)
- [2017] A Method for Finding Metabolic Pathways Using Atomic Group Tracking (Tlate)
- [2017] SSER: Species specific essential reactions database (Tlate)
- [2018] Presentation on shortest path calculations for two data sets from Metabolights repository. (TODlate)
- [2018] Temperature-Dependent Estimation of Gibbs Energies Using an Updated Group-Contribution Method (Tlate)
- [2018] Estimating Metabolic Equilibrium Constants: Progress and Future Challenges (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 10: Peripheral cocaine-blocking agents: new medications for cocaine dependence1The views and opinions expressed herein are those of the authors and do not necessarily reflect policies of the National Institute on Drug Abuse.1
- work_id: `W240563272`
- date/year: 1997-12-01 / 1997
- DOI: 10.1016/s0376-8716(97)00072-0
- Agreement: 8/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 10.5 years
- Median TA / TT / TI: 1997.0 / 2007.5 / 2007.5
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 8, 'TOAlate': 1}`

**Article excerpt**

> Peripheral cocaine-blocking agents: new medications for cocaine dependence1The views and opinions expressed herein are those of the authors and do not necessarily reflect policies of the National Institute on Drug Abuse.1 It is recognized that an ideal anti-cocaine treatment is to accelerate cocaine metabolism by producing biologically inactive metabolites via a route similar to the primary cocaine-metabolizing pathway, i.e., butyrylcholinesterase (BChE)-catalyzed hydrolysis of cocaine. BChE mutants with a higher catalytic activity against (-)-cocaine are highly desired for use as an exogenous enzyme in humans. To develop a rational design for high-activity mutants, we carried out free-energy perturbation (FEP) simulations on various mutations of the transition-state structures in addition to the corresponding free-enzyme structures by using an extended FEP procedure. The FEP simulations on the mutations of both the free-enzyme and transition-state structures allowed us to calculate the mutation-caused shift of the free-energy change from the free enzyme (BChE) to the transition state, and thus to theoretically predict the mutation-caused shift of the catalytic efficiency (kcat/KM)...

**Articles that later form/stabilize the same representative topic**

- [2008] Structure-and-mechanism-based design and discovery of therapeutics for cocaine overdose and addiction (Tlate)
- [2008] Most Efficient Cocaine Hydrolase Designed by Virtual Screening of Transition States (Tlate)
- [2009] Free-Energy Perturbation Simulation on Transition States and Redesign of Butyrylcholinesterase (Tlate)
- [2009] Model of Human Butyrylcholinesterase Tetramer by Homology Modeling and Dynamics Simulation (Tlate)
- [2009] Recent progress in protein drug design and discovery with a focus on novel approaches to the development of anticocaine medications (Tlate)
- [2009] Fundamental Reaction Mechanism and Free Energy Profile for (−)-Cocaine Hydrolysis Catalyzed by Cocaine Esterase (Tlate)
- [2010] A Thermally Stable Form of Bacterial Cocaine Esterase: A Potential Therapeutic Agent for Treatment of Cocaine Abuse (Tlate)
- [2010] Cocaine—why so lethal? (Tlate)
- [2010] Biochemical and molecular analysis of carboxylesterase‐mediated hydrolysis of cocaine and heroin (Tlate)
- [2010] Free Energy Perturbation Simulation on Transition States and High-Activity Mutants of Human Butyrylcholinesterase for (−)-Cocaine Hydrolysis (Tlate)
- [2010] Characterization of a high-activity mutant of human butyrylcholinesterase against (−)-cocaine (Tlate)
- [2010] Reaction Pathway and Free Energy Profile for Prechemical Reaction Step of Human Butyrylcholinesterase-Catalyzed Hydrolysis of (−)-Cocaine by Combined Targeted Molecular Dynamics and Potential of Mean Force Simulations (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 11: Specialist Periodical Reports of the Royal Society of Chemistry: Biosynthesis. Volume 6
- work_id: `W1588679088`
- date/year: 1982-04-01 / 1982
- DOI: 10.1016/0307-4412(82)90155-8
- Agreement: 8/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 9.0 years
- Median TA / TT / TI: 1982.0 / 1991.0 / 1991.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 8, 'Tlate': 1}`

**Article excerpt**

> Specialist Periodical Reports of the Royal Society of Chemistry: Biosynthesis. Volume 6 Since December 2019, the deadly novel severe acute respiratory syndrome coronavirus 2 (SARS-CoV-2) has caused the current COVID-19 pandemic. To date, vaccines are available in the developed countries to prevent the infection of this virus; however, medicines are necessary to help control COVID-19. Human coronavirus 229E (HCoV-229E) causes the common cold. The main protease (Mpro) is an essential enzyme required for the multiplication of these two viruses in the host cells, and thus is an appropriate candidate to screen potential medicinal compounds. Flavonols and dihydroflavonols are two groups of plant flavonoids. In this study, we report docking simulation with two Mpro enzymes and five flavonols and three dihydroflavonols, in vitro inhibition of the SARS-CoV-2 Mpro, and in vitro inhibition of the HCoV 229E replication. The docking simulation results predicted that (+)-dihydrokaempferol, (+)- dihydroquercetin, (+)-dihydromyricetin, kaempferol, quercetin, myricentin, isoquercitrin, and rutin could bind to at least two subsites (S1, S1’, S2, and S4) in the binding pocket and inhibit the activity...

**Articles that later form/stabilize the same representative topic**

- [2022] Disposition of Nirmatrelvir, an Orally Bioavailable Inhibitor of SARS-CoV-2 3C-Like Protease, across Animals and Humans (TODlate)
- [2022] Paxlovid: Mechanism of Action, Synthesis, and In Silico Study (TODlate)
- [2022] Development and patent synthesis of nirmatrelvir – the main component of the first oral drug against SARS-CoV-2 Paxlovid (TODlate)
- [2022] The history, mechanism, and perspectives of nirmatrelvir (PF-07321332): an orally bioavailable main protease inhibitor used in combination with ritonavir to reduce COVID-19-related hospitalizations (TODlate)
- [2022] Safety, Tolerability, and Pharmacokinetics of Intravenous Doses of PF‐07304814, a Phosphate Prodrug Protease Inhibitor for the Treatment of SARS‐CoV‐2, in Healthy Adult Participants (TODlate)
- [2022] A sustainable synthesis of the SARS-CoV-2 Mpro inhibitor nirmatrelvir, the active ingredient in Paxlovid (TODlate)
- [2022] Total synthesis of antiviral drug, nirmatrelvir (PF-07321332) (TODlate)
- [2023] Synthesis and crystal characteristics of nirmatrelvir (Tlate)
- [2023] Synthesis of optically active SARS-CoV-2 Mpro inhibitor drug nirmatrelvir (Paxlovid): an approved treatment of COVID-19 (Tlate)
- [2023] In vitro metabolic characterization of the SARS-CoV-2 papain-like protease inhibitors GRL0617 and HY-17542 (Tlate)
- [2023] Advances and challenges in using nirmatrelvir and its derivatives against SARS-CoV-2 infection (TODlate)
- [2023] Development of the Commercial Manufacturing Process for Nirmatrelvir in 17 Months (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 12: Utility bounds for nonconstant <i>Q</i>Δ<i>T</i> for heat‐integrated distillation sequence synthesis
- work_id: `W2102356172`
- date/year: 1985-09-01 / 1985
- DOI: 10.1002/aic.690310909
- Agreement: 8/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 7.0 years
- Median TA / TT / TI: 1985.0 / 1992.0 / 1992.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 8, 'TOAlate': 1}`

**Article excerpt**

> Utility bounds for nonconstant <i>Q</i>Δ<i>T</i> for heat‐integrated distillation sequence synthesis Abstract In earlier work the authors presented a simple method to synthesize heat‐integrated distillation sequences through the use of simple sketches on a diagram displaying temperature vs. enthalpy. Embedded in that work is the useful but in‐correct assumption that the reboiler/condenser heat loads and the temperature‐difference across the column are independent of the temperature (pressure) level at which the column is operated. This assumption of constancy is removed here, and it is shown how to calculate the minimum utility target using a small linear programming formulation. It is also shown how to use the results of this calculation to synthesize distillation sequences that approach the bound discovered. For the example problems solved, the minimum utility target calculated increases about 25 to 60% over that calculated assuming constant Q Δ T . The sequences synthesized based on this improved target are virtually the same as the constant Q Δ T method produces, suggesting that the earlier method is indeed a useful approach.

**Articles that later form/stabilize the same representative topic**

- [2005] Lubricating Oil Performance Assessment Using Signed Digraph and Matrix Approach (TODlate)
- [2005] The Development of Predictive Models for Non-Acidic Lubricity Agents (NALA) using Quantitative Structure Activity Relationships (QSAR) (TODlate)
- [2012] The Q.LIFE® Engine: A Work of Statistical Engineering (TODlate)
- [2013] Some azine and azole derivatives as antioxidant additives for lithium lubricating grease (TODlate)
- [2015] A Three-Dimensional Quantitative Structure Tribo-Ability Relationship Model (TODlate)
- [2016] Establishing quantitative structure tribo-ability relationship model using Bayesian regularization neural network (TODlate)
- [2016] Quantitative Structure Tribo-Ability Relationship for Organic Compounds as Lubricant Base Oils Using CoMFA and CoMSIA (TODlate)
- [2017] Prediction of the maximum nonseizure load of lubricant additives (Tlate)
- [2017] A new QSPR-based prediction model for biofuel lubricity (Tlate)
- [2017] Estimating antiwear properties of esters as potential lubricant-based oils using QSTR models with CoMFA and CoMSIA (Tlate)
- [2018] Prediction of viscosity index and pour point in ester lubricants using quantitative structure-property relationship (QSPR) (Tlate)
- [2019] Quantitative structure-properties relationship, molecular dynamic simulations and designs of some novel lubricant additives (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

# Neural Networks
Selected setting: UMAP=10, alignment=0.7, HDBSCAN min_cluster_size=10. High agreement threshold: TOAfirst by at least 7/9 models.

## Candidate 1: Letter to the editor
- work_id: `W4210911351`
- date/year: 1983-02-01 / 1983
- DOI: 10.1016/0025-5564(83)90055-x
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 22.0 years
- Median TA / TT / TI: 1983.0 / 2005.0 / 2005.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> Letter to the editor This paper proposes the online sequential extreme learning machine algorithm based on the recursive partial least-squares method (OS-ELM-RPLS). It is an improvement to the online sequential extreme learning machine based on recursive least-squares (OS-ELM-RLS) introduced in (Huang et al., 2005 [1]). Like in the batch extreme learning machine (ELM), in OS-ELM-RLS the input weights of a single-hidden layer feedforward neural network (SLFN) are randomly generated, however the output weights are obtained by a recursive least-squares (RLS) solution. However, due to multicollinearities in the columns of the hidden-layer output matrix caused by presence of redundant input variables or by the large number of hidden-layer neurons, the problem of estimation the output weights can become ill-conditioned. In order to circumvent or mitigate such ill-conditioning problem, it is proposed to replace the RLS method by the recursive partial least-squares (RPLS) method. OS-ELM-RPLS was applied and compared with three other methods over three real-world data sets. In all the experiments, the proposed method always exhibits the best prediction performance.

**Articles that later form/stabilize the same representative topic**

- [2007] A neural network model based on the multi-stage optimization approach for short-term food price forecasting in China (TODlate)
- [2007] An investigation and comparison of artificial neural network and time series models for Chinese food grain price forecasting (TODlate)
- [2009] Comparison of NNARX, ANN and ARIMA Techniques to Poultry Retail Price Forecasting (TODlate)
- [2009] Forecasting Model of Agricultural Products Prices in Wholesale Markets Based on Combined BP Neural Network -Time Series Model (TODlate)
- [2009] Using an artificial neural network to forecast the market share of Thai rice (TODlate)
- [2011] Prediction of Vegetable Price Based on Neural Network and Genetic Algorithm (TODlate)
- [2011] Forecasting of Litopenaeus Vannamei Prices with Artificial Neural Networks (TODlate)
- [2012] Price forecasting for agricultural products based on BP and RBF Neural Network (Tlate)
- [2012] Effect of Magnitude Differences in the Raw Data on Price Forecasting Using RBF Neural Network (Tlate)
- [2013] Agricultural Price Forecasting Using Neural Network Model: An Innovative Information Delivery System (Tlate)
- [2014] A Hybrid Neural Network and H-P Filter Model for Short-Term Vegetable Price Forecasting (Tlate)
- [2015] Study on Prediction of Chinese Food Price Based on Fuzzy Neutral Network (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 2: Introduction to Rock Mechanics
- work_id: `W1996085543`
- date/year: 1982-12-01 / 1982
- DOI: 10.1016/0013-7952(82)90015-1
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 6.0 years
- Median TA / TT / TI: 1982.0 / 1988.0 / 1988.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> Introduction to Rock Mechanics In this paper, a class of multiple derivative coupled reaction-diffusion neural networks with and without parameter uncertainties is investigated. Firstly, we analyze the passivity and synchronization of the proposed network models and derive several criteria based on inequality techniques. Furthermore, a pinning control strategy is also developed to ensure that the proposed networks can achieve passivity and synchronization. Finally, a numerical example is presented to verify the effectiveness of the obtained criteria.

**Articles that later form/stabilize the same representative topic**

- [1998] Global Attractivity in Delayed Hopfield Neural Network Models (Tlate)
- [1999] On the Global Convergence of a Class of Functional Differential Equations with Applications in Neural Network Theory (Tlate)
- [1999] Complete stability of Hopfield neural networks with delay (Tlate)
- [2000] Global stability analysis in delayed Hopfield neural network models (Tlate)
- [2001] Invariant and attracting sets of Hopfield neural networks with delay (Tlate)
- [2001] Stabilization role of inhibitory self-connections in a delayed neural network (Tlate)
- [2001] An exponential convergence estimate for analog neural networks with delay (Tlate)
- [2001] Global dynamics of Hopfield neural networks involving variable delays (Tlate)
- [2002] A new approach to stability of neural networks with time-varying delays (Tlate)
- [2002] Stability for Hopfield Neural Networks With Time Delay (Tlate)
- [2002] On exponential stability of delayed neural networks with a general class of activation functions (Tlate)
- [2002] An estimation of upperbound of delays for global asymptotic stability of delayed Hopfield neural networks (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 3: ART 2: self-organization of stable category recognition codes for analog input patterns
- work_id: `W4250621041`
- date/year: 1987-12-01 / 1987
- DOI: 10.1364/ao.26.004919
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 4.0 years
- Median TA / TT / TI: 1987.0 / 1991.0 / 1991.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> ART 2: self-organization of stable category recognition codes for analog input patterns Adaptive resonance architectures are neural networks that self-organize stable pattern recognition codes in real-time in response to arbitrary sequences of input patterns. This article introduces ART 2, a class of adaptive resonance architectures which rapidly self-organize pattern recognition categories in response to arbitrary sequences of either analog or binary input patterns. In order to cope with arbitrary sequences of analog input patterns-ART 2 architectures embody solutions to a number of design principles, such as the stability-plasticity tradeoff, the search-direct access tradeoff, and the match-reset tradeoff. In these architectures, top-down learned expectation and matching mechanisms are critical in self-stabilizing the code learning process. A parallel search scheme updates itself adaptively as the learning process unfolds, and realizes a form of real-time hypothesis discovery, testing, learning, and recognition. After learning selfstabilizes, the search process is automatically disengaged. Thereafter input patterns directly access their recognition codes without any search. Thus ...

**Articles that later form/stabilize the same representative topic**

- [1992] A new neural network model based approach to unsupervised image segmentation (TOAlate)
- [1993] Self-organizing feature maps for image segmentation (TOAlate)
- [1994] A connectionist approach for clustering with applications in image analysis (TOAlate)
- [1994] &lt;title&gt;Image segmentation by nonsupervised neural networks&lt;/title&gt; (TOAlate)
- [1995] A multilayer self-organizing feature map for range image segmentation (TOAlate)
- [1996] A hierarchical neural network and its application to image segmentation (TOAlate)
- [1997] A two-stage process for accurate image segmentation (TOAlate)
- [1997] Multiscale image segmentation using a hierarchical self-organizing map (TOAlate)
- [2002] A Two Stage Neural Architecture for Segmentation and Superquadrics Recovery from Range Data (Tlate)
- [2002] Segmentation of color images using a two-stage self-organizing network (Tlate)
- [2002] Automatic multilevel thresholding for image segmentation by the growing time adaptive self-organizing map (Tlate)
- [2002] A robust two-stage system for image segmentation (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 4: Economic prediction using neural networks: the case of IBM daily stock returns
- work_id: `W2120224355`
- date/year: 1988-01-01 / 1988
- DOI: 10.1109/icnn.1988.23959
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 3.0 years
- Median TA / TT / TI: 1988.0 / 1991.0 / 1991.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> Economic prediction using neural networks: the case of IBM daily stock returns A report is presented of some results of an ongoing project using neural-network modeling and learning techniques to search for and decode nonlinear regularities in asset price movements. The author focuses on the case of IBM common stock daily returns. Having to deal with the salient features of economic data highlights the role to be played by statistical inference and requires modifications to standard learning techniques which may prove useful in other contexts.< <ETX xmlns:mml="http://www.w3.org/1998/Math/MathML" xmlns:xlink="http://www.w3.org/1999/xlink">&gt;</ETX>

**Articles that later form/stabilize the same representative topic**

- [1991] CLS: an adaptive learning procedure and its application to time series forecasting (TODlate)
- [1991] Generalization by weight-elimination applied to currency exchange rate prediction (TODlate)
- [1992] Currency exchange rate forecasting by error backpropagation (Tlate)
- [1995] Model-free forecasting for nonlinear time series (with application to exchange rates) (TODlate)
- [1995] Forecasting exchange rates using feedforward and recurrent neural networks (TODlate)
- [1995] Leading edge forecasting techniques for exchange rate prediction (TODlate)
- [1996] The 1994 symposium on nonlinear dynamics and econometrics (Tlate)
- [1996] Forecasting foreign exchange rates using recurrent neural networks (TODlate)
- [1997] Financial forecasting for business and economics (Tlate)
- [1997] Comparing the forecasting performance of neural networks and forward exchange rates (Tlate)
- [1998] Forecasting Exchange Rates Using Neural Networks for Technical Trading Rules (Tlate)
- [1998] Exchange Rate Trading Using a Fast Retraining Procedure for Generalised Radial Basis Function Networks (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 5: CNN cloning template: hole-filler
- work_id: `W2018728595`
- date/year: 1990-05-01 / 1990
- DOI: 10.1109/31.55004
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 2.0 years
- Median TA / TT / TI: 1990.0 / 1992.0 / 1992.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> CNN cloning template: hole-filler A CNN (cellular neural network) template for hole-filling is reported. There are many holes in Japanese characters and the CNN described can be used in addition to a connected-component-detector CNN for Japanese character recognition. It is expected that the hole-filler can probably also be used for other 2-D image recognition problems.< <ETX xmlns:mml="http://www.w3.org/1998/Math/MathML" xmlns:xlink="http://www.w3.org/1999/xlink">&gt;</ETX>

**Articles that later form/stabilize the same representative topic**

- [1992] Template design of cellular neural networks using code theory for object counting (Tlate)
- [1993] Stability analysis of generalized cellular neural networks (Tlate)
- [1993] Dynamic properties of cellular neural networks (Tlate)
- [1993] A new parameter range for the stability of opposite-sign cellular neural networks (Tlate)
- [1993] The CNN paradigm (Tlate)
- [1993] The CNN is universal as the Turing machine (Tlate)
- [1993] Design of robust cellular neural networks (Tlate)
- [1996] DESIGN AND LEARNING WITH CELLULAR NEURAL NETWORKS (Tlate)
- [1996] DISCRETE TIME INTERCONNECTED CELLULAR NEURAL NETWORKS WITHIN NLq THEORY (Tlate)
- [1998] Linguistic flow in fuzzy discrete-time cellular neural networks and its stability (Tlate)
- [1999] Cellular Neural Networks (Tlate)
- [1999] Some Applications of CNNs (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 6: Stock market prediction system with modular neural networks
- work_id: `W1983220355`
- date/year: 1990-01-01 / 1990
- DOI: 10.1109/ijcnn.1990.137535
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 1.0 years
- Median TA / TT / TI: 1990.0 / 1991.0 / 1991.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> Stock market prediction system with modular neural networks A discussion is presented of a buying- and selling-time prediction system for stocks on the Tokyo Stock Exchange and the analysis of internal representation. The system is based on modular neural networks. The authors developed a number of learning algorithms and prediction methods for the TOPIX (Tokyo Stock Exchange Prices Indexes) prediction system. The prediction system achieved accurate predictions, and the simulation on stocks trading showed an excellent profit

**Articles that later form/stabilize the same representative topic**

- [1991] CLS: an adaptive learning procedure and its application to time series forecasting (TODlate)
- [1991] Generalization by weight-elimination applied to currency exchange rate prediction (TODlate)
- [1992] Currency exchange rate forecasting by error backpropagation (Tlate)
- [1995] Model-free forecasting for nonlinear time series (with application to exchange rates) (TODlate)
- [1995] Forecasting exchange rates using feedforward and recurrent neural networks (TODlate)
- [1995] Leading edge forecasting techniques for exchange rate prediction (TODlate)
- [1996] The 1994 symposium on nonlinear dynamics and econometrics (Tlate)
- [1996] Forecasting foreign exchange rates using recurrent neural networks (TODlate)
- [1997] Financial forecasting for business and economics (Tlate)
- [1997] Comparing the forecasting performance of neural networks and forward exchange rates (Tlate)
- [1998] Forecasting Exchange Rates Using Neural Networks for Technical Trading Rules (Tlate)
- [1998] Exchange Rate Trading Using a Fast Retraining Procedure for Generalised Radial Basis Function Networks (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 7: Stock price prediction using neural networks: A project report
- work_id: `W2068805783`
- date/year: 1990-06-01 / 1990
- DOI: 10.1016/0925-2312(90)90013-h
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 1.0 years
- Median TA / TT / TI: 1990.0 / 1991.0 / 1991.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> Stock price prediction using neural networks: A project report We analyzed the possibility of predicting stock prices on a short-term, day-to-day basis with help of neural networks by studying three important German stocks chosen at random (BASF, COMMERZBANK, MERCEDES). We examined the use of PERCEPTRON, ADALINE, MADALINE and BACK-PROPAGATION networks. The results were encouraging. Within short prediction time spans (10 days), we achieved a very hight degree of accuracy of up to 90%. With a BACK-PROPAGATION network we carried out an absolute-value prediction. The network was thereby able to recognize on its own an obvious heuristic and showed a behaviour similar to the exponential smoothing algorithm. The results we achieved led us to expect that neural network could considerably improve the prognosis of stock prices (and more generally, the prognosis of semi-chaotic time series) in the future. Nevertheless considerable improvements are needed in the theory of neural networks, as practicable methods to support the design of neural networks for specific applications are not available yet.

**Articles that later form/stabilize the same representative topic**

- [1991] CLS: an adaptive learning procedure and its application to time series forecasting (TODlate)
- [1991] Generalization by weight-elimination applied to currency exchange rate prediction (TODlate)
- [1992] Currency exchange rate forecasting by error backpropagation (Tlate)
- [1995] Model-free forecasting for nonlinear time series (with application to exchange rates) (TODlate)
- [1995] Forecasting exchange rates using feedforward and recurrent neural networks (TODlate)
- [1995] Leading edge forecasting techniques for exchange rate prediction (TODlate)
- [1996] The 1994 symposium on nonlinear dynamics and econometrics (Tlate)
- [1996] Forecasting foreign exchange rates using recurrent neural networks (TODlate)
- [1997] Financial forecasting for business and economics (Tlate)
- [1997] Comparing the forecasting performance of neural networks and forward exchange rates (Tlate)
- [1998] Forecasting Exchange Rates Using Neural Networks for Technical Trading Rules (Tlate)
- [1998] Exchange Rate Trading Using a Fast Retraining Procedure for Generalised Radial Basis Function Networks (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 8: Interval Methods in Knowledge Representation
- work_id: `W4234022843`
- date/year: 1997-02-01 / 1997
- DOI: 10.1142/s0218488597000099
- Agreement: 8/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 21.0 years
- Median TA / TT / TI: 1997.0 / 2018.0 / 2018.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 8, 'TOAlate': 1}`

**Article excerpt**

> Interval Methods in Knowledge Representation Please send your abstracts or copies of papers that you want to see reviewed here to vladik@cs.utep.edu, or by regular mail to: Vladik Kreinovich, Department of Computer Science, University of Texas at El Paso, El Paso, TX 79968, USA.

**Articles that later form/stabilize the same representative topic**

- [2018] Interval Methods in Knowledge Representation (Tfirst)
- [2018] Interval Methods in Knowledge Representation (Tfirst)
- [2018] Interval Methods in Knowledge Representation (Tfirst)
- [2018] Interval Methods in Knowledge Representation (Tfirst)
- [2018] Interval Methods in Knowledge Representation (Tfirst)
- [2018] Interval Methods in Knowledge Representation (Tfirst)
- [2019] Interval Methods in Knowledge Representation (Tlate)
- [2019] Interval Methods in Knowledge Representation (Tlate)
- [2019] Interval Methods in Knowledge Representation (Tlate)
- [2019] Interval Methods in Knowledge Representation (Tlate)
- [2019] Interval Methods in Knowledge Representation (Tlate)
- [2022] Interval Methods in Knowledge Representation (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 9: Incremental learning by VSF network and its chaotic effects
- work_id: `W1580041964`
- date/year: 2004-03-22 / 2004
- DOI: 10.1109/ijcnn.2003.1223801
- Agreement: 8/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 9.0 years
- Median TA / TT / TI: 2004.0 / 2013.0 / 2013.0
- Representative model: `bge_m3`
- Label counts across models: `{'TODlate': 1, 'TOAfirst': 8}`

**Article excerpt**

> Incremental learning by VSF network and its chaotic effects When a system tries to recognize its external world, it should segment information on the 'world'. In this paper, we propose the vibration synchronize function network (VSF-network) that is a neural network model for segmenting information from the external world. We start with a discussion of the relation of information encoded into neural networks and its situation. In the next paragraph an overview of VSF-network and learning algorithm of VSF-network are given. Our VSF-network has been applied for the behavior acquisition of a rover avoiding obstacles. Finally, we discuss performances of VSF-network observed in this application.

**Articles that later form/stabilize the same representative topic**

- [2013] Selective Weight Update for Neural Network – Its Backgrounds (Tfirst)
- [2014] Vibrate Synchronize Function neural network model — Its backgrounds (Tlate)
- [2016] Learning Symbols by Neural Network (Tlate)
- [2017] Vibrated synchronization features neural network (Tlate)
- [2018] Analysis of inner structure of VSF-Network (Tlate)
- [2021] Deep neural network for dynamic symbol (Tlate)
- [2022] The Role of Chaotic Neural Networks in EVSF-Network (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 10: Development of a personal-computer-based intelligent tutoring system
- work_id: `W824638451`
- date/year: 1990-01-01 / 1990
- DOI: 10.1016/0957-4174(90)90080-e
- Agreement: 8/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 8.0 years
- Median TA / TT / TI: 1990.0 / 1998.0 / 1998.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 8, 'TODlate': 1}`

**Article excerpt**

> Development of a personal-computer-based intelligent tutoring system Gaussian kernel Support Vector Machines (SVMs) deliver state-of-the-art generalization performance for non-linear classification, but the time complexity of their training process is at least quadratic w.r.t. the size of training set, preventing them from scaling up on large datasets. To address this issue, we propose a novel approach to large-scale kernel SVMs in sublinear time w.r.t. the size of training set, which combines three well-known and efficient techniques with theoretical guarantees. First, we subsample massive samples to reduce the sample size. Then, we use the random Fourier feature mapping on the subsamples to construct explicit random feature space where we can train a linear SVM to approximate the corresponding Gaussian kernel SVM. Finally, we use parallel algorithms to make our approach more scalable. Deriving the upper bounds of kernel matrix approximation error, hypothesis error and excess risk w.r.t. the size of training set and the dimension of random feature space, we establish the theoretical foundation of our proposed approach. In this way, we can reduce the time complexity of training ker...

**Articles that later form/stabilize the same representative topic**

- [2003] Choosing multiple parameters for SVM based on genetic algorithm (TODlate)
- [2004] Determining Optimal Decision Model for Support Vector Machine by Genetic Algorithm (TODlate)
- [2004] Model Selection for Support Vector Classifiers via Genetic Algorithms. An Application to Medical Decision Support (TODlate)
- [2005] Model selection of SVMs using GA approach (TODlate)
- [2005] Evolutionary tuning of multiple SVM parameters (TODlate)
- [2005] SELECCIÓN DE HIPERPARÁMETROS EN MÁQUINAS DE SOPORTE VECTORIAL UTILIZANDO ADAPTACIÓN DE MATRIZ DE COVARIANZA (TODlate)
- [2006] PSO-Based Hyper-Parameters Selection for LS-SVM Classifiers (TODlate)
- [2006] An Evolutionary Approach to Automatic Kernel Construction (Tlate)
- [2006] Parameters selection for SVR based on PSO (TODlate)
- [2006] New approach to training support vector machine (TODlate)
- [2006] Intelligent Combination of Kernels Information for Improved Classification (Tlate)
- [2006] Making indefinite kernel learning practical (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 11: Nonlinear dynamics on VSF-network
- work_id: `W1545838825`
- date/year: 2006-01-05 / 2006
- DOI: 10.1109/ijcnn.2005.1555945
- Agreement: 8/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 7.0 years
- Median TA / TT / TI: 2006.0 / 2013.0 / 2013.0
- Representative model: `bge_m3`
- Label counts across models: `{'TODlate': 1, 'TOAfirst': 8}`

**Article excerpt**

> Nonlinear dynamics on VSF-network In this paper, dynamics of VSF-network (vibration synchronizing function network) is investigated. VSF-network is a model of neural networks that segments information from external world and fixes the segmented information. VSF-network is a hybrid neural network, and the chaos neuron is used for the hidden layer of it. VSF-network articulates information with the neuron cluster generated by the synchronizing vibration that the chaos neuron in hidden layer shows. We analyze the dynamics of generating the neuron cluster. Factors affecting cluster generation are investigated. The stability and the bifurcation of the neuron cluster and factors affecting cluster generation are investigated.

**Articles that later form/stabilize the same representative topic**

- [2013] Selective Weight Update for Neural Network – Its Backgrounds (Tfirst)
- [2014] Vibrate Synchronize Function neural network model — Its backgrounds (Tlate)
- [2016] Learning Symbols by Neural Network (Tlate)
- [2017] Vibrated synchronization features neural network (Tlate)
- [2018] Analysis of inner structure of VSF-Network (Tlate)
- [2021] Deep neural network for dynamic symbol (Tlate)
- [2022] The Role of Chaotic Neural Networks in EVSF-Network (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 12: An Accurate Model for Short-Term Load Forecasting
- work_id: `W1986721032`
- date/year: 1981-09-01 / 1981
- DOI: 10.1109/tpas.1981.316967
- Agreement: 8/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 7.0 years
- Median TA / TT / TI: 1981.0 / 1988.0 / 1988.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 8, 'Tlate': 1}`

**Article excerpt**

> An Accurate Model for Short-Term Load Forecasting This paper presents a simple algorithm for precise short-term load forecasting. This forecast is essentially for monitoring and controlling power system operation. An adaptive model based on records of the hourly loads and weather informations is introduced. Detection for the bad data is made. The daily and weekly correlations are considered. An adaptive error estimation ( mean and variance ) is used to have the expected loads on a probabilistic base. The proposed model has the advantage of low storage requirements and quick calculations easily implemented in on-line computer system. Application of the proposed algorithm on real data banks is made and a reasonable accuracy is obtained.

**Articles that later form/stabilize the same representative topic**

- [1994] Short-term load forecasting by a neural network and a refined genetic algorithm (Tlate)
- [1995] Application of radial basis function neural network model for short-term load forecasting (TODlate)
- [1996] Genetic-based multilayered perception for Taiwan power system short-term load forecasting (TODlate)
- [1998] Evolving artificial neural networks for short term load forecasting (TODlate)
- [1999] Daily Peak Load Forecasting by Structured Representation on Genetic Algorithms for Function Fitting (TODlate)
- [2002] Short term load forecasting using genetic algorithm and neural networks (TODlate)
- [2002] An adaptive power system load forecasting scheme using a genetic algorithm embedded neural network (TODlate)
- [2003] A novel GA-based neural network for short-term load forecasting (Tlate)
- [2003] A novel genetic-algorithm-based neural network for short-term load forecasting (Tlate)
- [2005] Short-term load forecasting using general regression neural network (Tfirst)
- [2007] Power Load Forecast Model of Genetic Neural Network Based on Tabu Search (Tlate)
- [2008] Short-Term Load Forecasting Based on Improved Gene Expression Programming (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

# Graph Neural Networks / GNN
Selected setting: UMAP=10, alignment=0.5, HDBSCAN min_cluster_size=10. High agreement threshold: TOAfirst by at least 7/9 models.

## Candidate 1: A subgraph isomorphism algorithm using resolution
- work_id: `W2093152516`
- date/year: 1981-01-01 / 1981
- DOI: 10.1016/0031-3203(81)90093-5
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 16.0 years
- Median TA / TT / TI: 1981.0 / 1997.0 / 1997.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> A subgraph isomorphism algorithm using resolution An efficient algorithm for subgraph isomorphism is presented. It combines tree search with relaxation by using resolution. Bitwise parallelism, which is an important factor in speed, is achieved during the resolution process even though a sequential computer is used. The algorithm can be easily modified to apply to multi-relation labeled graphs, attributed graphs and some higher order structures such as arrangements.

**Articles that later form/stabilize the same representative topic**

- [2009] Node matching between complex networks (TODlate)
- [2010] Iterative node matching between complex networks (TODlate)
- [2010] ONE-TO-MANY NODE MATCHING BETWEEN COMPLEX NETWORKS (TODlate)
- [2013] A Bayesian method for matching two similar graphs without seeds (TODlate)
- [2014] Mathematic model of node matching based on adjacency matrix and evolutionary solutions (TODlate)
- [2015] Growing a graph matching from a handful of seeds (TODlate)
- [2015] Maximal Assortative Matching and Maximal Dissortative Matching for Complex Network Graphs (TODlate)
- [2019] Graph matching on social networks without any side information (TODlate)
- [2020] Vertex nomination via seeded graph matching (Tlate)
- [2020] Error-tolerant graph matching in linear computational cost using an initial small partial matching (Tlate)
- [2021] Efficient and High-Quality Seeded Graph Matching: Employing Higher-order Structural Information (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 2: Subgraph error-correcting isomorphisms for syntactic pattern recognition
- work_id: `W2045527716`
- date/year: 1983-01-01 / 1983
- DOI: 10.1109/tsmc.1983.6313029
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 14.0 years
- Median TA / TT / TI: 1983.0 / 1997.0 / 1997.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> Subgraph error-correcting isomorphisms for syntactic pattern recognition The structure-preserved error-correcting graph isomorphism proposed by Tsai and Fu (1979) for matching patterns represented by attributed relational graphs is extended to the case of subgraphs. The resulting subgraph error-correcting isomorphism, which includes the structure-preserved error-correcting graph isomorphism as a special case, is useful for recognizing partially viewed or structurally distorted patterns. After formulating a subgraph error-correcting isomorphism as a state-space tree-search problem, heuristic information useful for speeding up the search is suggested and an ordered-search algorithm is proposed for finding an optimal subgraph error-correcting isomorphism.

**Articles that later form/stabilize the same representative topic**

- [2009] Node matching between complex networks (TODlate)
- [2010] Iterative node matching between complex networks (TODlate)
- [2010] ONE-TO-MANY NODE MATCHING BETWEEN COMPLEX NETWORKS (TODlate)
- [2013] A Bayesian method for matching two similar graphs without seeds (TODlate)
- [2014] Mathematic model of node matching based on adjacency matrix and evolutionary solutions (TODlate)
- [2015] Growing a graph matching from a handful of seeds (TODlate)
- [2015] Maximal Assortative Matching and Maximal Dissortative Matching for Complex Network Graphs (TODlate)
- [2019] Graph matching on social networks without any side information (TODlate)
- [2020] Vertex nomination via seeded graph matching (Tlate)
- [2020] Error-tolerant graph matching in linear computational cost using an initial small partial matching (Tlate)
- [2021] Efficient and High-Quality Seeded Graph Matching: Employing Higher-order Structural Information (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 3: Entropy and Distance of Random Graphs with Application to Structural Pattern Recognition
- work_id: `W1971105294`
- date/year: 1985-09-01 / 1985
- DOI: 10.1109/tpami.1985.4767707
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 12.0 years
- Median TA / TT / TI: 1985.0 / 1997.0 / 1997.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> Entropy and Distance of Random Graphs with Application to Structural Pattern Recognition The notion of a random graph is formally defined. It deals with both the probabilistic and the structural aspects of relational data. By interpreting an ensemble of attributed graphs as the outcomes of a random graph, we can use its lower order distribution to characterize the ensemble. To reflect the variability of a random graph, Shannon's entropy measure is used. To synthesize an ensemble of attributed graphs into the distribution of a random graph (or a set of distributions), we propose a distance measure between random graphs based on the minimum change of entropy before and after their merging. When the ensemble contains more than one class of pattern graphs, the synthesis process yields distributions corresponding to various classes. This process corresponds to unsupervised learning in pattern classification. Using the maximum likelihood rule and the probability computed for the pattern graph, based on its matching with the random graph distributions of different classes, we can classify the pattern graph to a class.

**Articles that later form/stabilize the same representative topic**

- [2009] Node matching between complex networks (TODlate)
- [2010] Iterative node matching between complex networks (TODlate)
- [2010] ONE-TO-MANY NODE MATCHING BETWEEN COMPLEX NETWORKS (TODlate)
- [2013] A Bayesian method for matching two similar graphs without seeds (TODlate)
- [2014] Mathematic model of node matching based on adjacency matrix and evolutionary solutions (TODlate)
- [2015] Growing a graph matching from a handful of seeds (TODlate)
- [2015] Maximal Assortative Matching and Maximal Dissortative Matching for Complex Network Graphs (TODlate)
- [2019] Graph matching on social networks without any side information (TODlate)
- [2020] Vertex nomination via seeded graph matching (Tlate)
- [2020] Error-tolerant graph matching in linear computational cost using an initial small partial matching (Tlate)
- [2021] Efficient and High-Quality Seeded Graph Matching: Employing Higher-order Structural Information (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 4: A digraph equation for homomorphic images
- work_id: `W2114371657`
- date/year: 1986-01-01 / 1986
- DOI: 10.1155/s0161171286000510
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 11.0 years
- Median TA / TT / TI: 1986.0 / 1997.0 / 1997.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> A digraph equation for homomorphic images The definitions of a homomorphism and a contraction of a graph are generalized to digraphs. Solutions are given to the graph equation<mml:math xmlns:mml="http://www.w3.org/1998/Math/MathML" alttext="$\overline {\phi \left( D \right)} = \theta _\phi \left( {\bar D} \right)$"><mml:mrow><mml:mover accent="true"><mml:mrow><mml:mi>ϕ</mml:mi><mml:mrow><mml:mo>(</mml:mo><mml:mi>D</mml:mi><mml:mo>)</mml:mo></mml:mrow></mml:mrow><mml:mo stretchy="true">¯</mml:mo></mml:mover><mml:mo>=</mml:mo><mml:msub><mml:mi>θ</mml:mi><mml:mi>ϕ</mml:mi></mml:msub><mml:mrow><mml:mo>(</mml:mo><mml:mover accent="true"><mml:mi>D</mml:mi><mml:mo>¯</mml:mo></mml:mover><mml:mo>)</mml:mo></mml:mrow></mml:mrow></mml:math>.

**Articles that later form/stabilize the same representative topic**

- [2007] General Solution for Supervised Graph Embedding (TOAfirst)
- [2008] Solution for supervised graph embedding: A case study (TOAfirst)
- [2008] ANALYSIS OF SOLUTION FOR SUPERVISED GRAPH EMBEDDING (TOAfirst)
- [2011] Feature extraction using two-dimensional local graph embedding based on maximum margin criterion (TOAfirst)
- [2013] Cross-view Graph Embedding (Tfirst)
- [2013] Graph-Laplacian PCA: Closed-Form Solution and Robustness (Tfirst)
- [2015] Graph Embedding Exploiting Subclasses (Tlate)
- [2016] Discriminative sparsity preserving graph embedding (Tlate)
- [2020] Discriminative globality and locality preserving graph embedding for dimensionality reduction (Tlate)
- [2021] Theoretical framework in graph embedding-based discriminant dimensionality reduction (Tlate)
- [2024] Discriminative Regression With Adaptive Graph Diffusion (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 5: Managerial decision analysis
- work_id: `W2323805884`
- date/year: 1989-01-01 / 1989
- DOI: 10.1016/0377-2217(89)90479-7
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 8.0 years
- Median TA / TT / TI: 1989.0 / 1997.0 / 1997.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> Managerial decision analysis Bipartite graph matching has been demonstrated to be one of the most efficient algorithms to solve error-tolerant graph matching. This algorithm is based on defining a cost matrix between the whole nodes of both graphs and solving the nodes' correspondence through a linear assignment method (for instance, Hungarian or Jonker–Volgenant methods). Recently, two versions of this algorithm have been published called Fast Bipartite and Square Fast Bipartite. They compute the same distance value than Bipartite but with a reduced runtime if some restrictions on the edit costs are considered. In this paper, we do not present a new algorithm but we compare the three versions of Bipartite algorithm and show how the violation of the theoretically imposed restrictions in Fast Bipartite and Square Fast Bipartite do not affect the algorithm's performance. That is, in practice, we show that these restrictions do not affect the optimality of the algorithm and so, the three algorithms obtain similar distances and recognition ratios in classification applications although the restrictions do not hold. Moreover, we conclude that the Square Fast Bipartite with the Jonker–Vo...

**Articles that later form/stabilize the same representative topic**

- [2009] Node matching between complex networks (TODlate)
- [2010] Iterative node matching between complex networks (TODlate)
- [2010] ONE-TO-MANY NODE MATCHING BETWEEN COMPLEX NETWORKS (TODlate)
- [2013] A Bayesian method for matching two similar graphs without seeds (TODlate)
- [2014] Mathematic model of node matching based on adjacency matrix and evolutionary solutions (TODlate)
- [2015] Growing a graph matching from a handful of seeds (TODlate)
- [2015] Maximal Assortative Matching and Maximal Dissortative Matching for Complex Network Graphs (TODlate)
- [2019] Graph matching on social networks without any side information (TODlate)
- [2020] Vertex nomination via seeded graph matching (Tlate)
- [2020] Error-tolerant graph matching in linear computational cost using an initial small partial matching (Tlate)
- [2021] Efficient and High-Quality Seeded Graph Matching: Employing Higher-order Structural Information (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 6: A MRF Based Random Graph Modelling the Human Cortical Topography
- work_id: `W1512538053`
- date/year: 1995-01-01 / 1995
- DOI: 10.1007/978-3-540-49197-2_20
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 6.0 years
- Median TA / TT / TI: 1995.0 / 2001.0 / 2001.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> A MRF Based Random Graph Modelling the Human Cortical Topography This paper presents a project aiming at the automatic detection and recognition of the human cortical sulci in a 3D magnetic resonance image. The two first steps of this project (automatic extraction of an attributed relational graph (ARG) representing the individual cortical topography, constitution of a database of labelled ARGs) are briefly described. Then, a probabilistic structural model of the cortical topography is inferred from the database. This model, which is a structural prototype whose nodes can split into pieces according to syntactic constraints, relies on several original interpretations of the inter-individual structural variability of the cortical topography. This prototype is endowed with a random graph structure taking into account this anatomical variability. The recognition process is formalized as a labelling problem whose solution, defined as the maximum a posteriori estimate of a Markovian random field (MRF), is obtained using simulated annealing.

**Articles that later form/stabilize the same representative topic**

- [2009] Node matching between complex networks (TODlate)
- [2010] Iterative node matching between complex networks (TODlate)
- [2010] ONE-TO-MANY NODE MATCHING BETWEEN COMPLEX NETWORKS (TODlate)
- [2013] A Bayesian method for matching two similar graphs without seeds (TODlate)
- [2014] Mathematic model of node matching based on adjacency matrix and evolutionary solutions (TODlate)
- [2015] Growing a graph matching from a handful of seeds (TODlate)
- [2015] Maximal Assortative Matching and Maximal Dissortative Matching for Complex Network Graphs (TODlate)
- [2019] Graph matching on social networks without any side information (TODlate)
- [2020] Vertex nomination via seeded graph matching (Tlate)
- [2020] Error-tolerant graph matching in linear computational cost using an initial small partial matching (Tlate)
- [2021] Efficient and High-Quality Seeded Graph Matching: Employing Higher-order Structural Information (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 7: Modeling and broadening temporal user interest in personalized news recommendation
- work_id: `W2013955429`
- date/year: 2014-06-01 / 2014
- DOI: 10.1016/j.eswa.2013.11.020
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 5.0 years
- Median TA / TT / TI: 2014.0 / 2019.0 / 2019.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> Modeling and broadening temporal user interest in personalized news recommendation User profiling is an important step for solving the problem of personalized news recommendation. Traditional user profiling techniques often construct profiles of users based on static historical data accessed by users. However, due to the frequent updating of news repository, it is possible that a user's fine-grained reading preference would evolve over time while his/her long-term interest remains stable. Therefore, it is imperative to reason on such preference evaluation for user profiling in news recommenders. Besides, in content-based news recommenders, a user's preference tends to be stable due to the mechanism of selecting similar content-wise news articles with respect to the user's profile. To activate users' reading motivations, a successful recommender needs to introduce "somewhat novel" articles to users. In this paper, we initially provide an experimental study on the evolution of user interests in real-world news recommender systems, and then propose a novel recommendation approach, in which the long-term and short-term reading preferences of users are seamlessly integrated when recomme...

**Articles that later form/stabilize the same representative topic**

- [2019] Neural News Recommendation with Heterogeneous User Behavior (Tfirst)
- [2019] Neural News Recommendation with Multi-Head Self-Attention (Tfirst)
- [2019] Next News Recommendation via Knowledge-Aware Sequential Model (Tfirst)
- [2019] Dynamic News Recommendation with Hierarchical Attention Network (Tfirst)
- [2020] News Recommender System: A review of recent progress, challenges, and opportunities (Tlate)
- [2020] Graph neural news recommendation with long-term and short-term interest modeling (Tlate)
- [2020] KSR: Knowledge-based Sequential News Recommendation System (Tlate)
- [2020] HyperNews: Simultaneous News Recommendation and Active-Time Prediction via a Double-Task Deep Neural Network (Tlate)
- [2020] User Modeling with Click Preference and Reading Satisfaction for News Recommendation (Tlate)
- [2020] MVL: Multi-View Learning for News Recommendation (Tlate)
- [2020] Context-aware Graph Embedding for Session-based News Recommendation (Tlate)
- [2020] News Recommendation with Topic-Enriched Knowledge Graphs (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 8: <i>SubGemini</i>
- work_id: `W2134152592`
- date/year: 1993-01-01 / 1993
- DOI: 10.1145/157485.164556
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 5.0 years
- Median TA / TT / TI: 1993.0 / 1998.0 / 1998.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> <i>SubGemini</i> Article Free Access Share on SubGemini: identifying subcircuits using a fast subgraph isomorphism algorithm Authors: Miles Ohlrich View Profile , Carl Ebeling View Profile , Eka Ginting View Profile , Lisa Sather View Profile Authors Info & Claims DAC '93: Proceedings of the 30th international Design Automation ConferenceJuly 1993 Pages 31–37https://doi.org/10.1145/157485.164556Online:01 July 1993Publication History 80citation942DownloadsMetricsTotal Citations80Total Downloads942Last 12 Months56Last 6 weeks9 Get Citation AlertsNew Citation Alert added!This alert has been successfully added and will be sent to:You will be notified whenever a record that you have chosen has been cited.To manage your alert preferences, click on the button below.Manage my AlertsNew Citation Alert!Please log in to your account Save to BinderSave to BinderCreate a New BinderNameCancelCreateExport CitationPublisher SiteeReaderPDF

**Articles that later form/stabilize the same representative topic**

- [2009] Node matching between complex networks (TODlate)
- [2010] Iterative node matching between complex networks (TODlate)
- [2010] ONE-TO-MANY NODE MATCHING BETWEEN COMPLEX NETWORKS (TODlate)
- [2013] A Bayesian method for matching two similar graphs without seeds (TODlate)
- [2014] Mathematic model of node matching based on adjacency matrix and evolutionary solutions (TODlate)
- [2015] Growing a graph matching from a handful of seeds (TODlate)
- [2015] Maximal Assortative Matching and Maximal Dissortative Matching for Complex Network Graphs (TODlate)
- [2019] Graph matching on social networks without any side information (TODlate)
- [2020] Vertex nomination via seeded graph matching (Tlate)
- [2020] Error-tolerant graph matching in linear computational cost using an initial small partial matching (Tlate)
- [2021] Efficient and High-Quality Seeded Graph Matching: Employing Higher-order Structural Information (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 9: Cold-start news recommendation with domain-dependent browse graph
- work_id: `W2138101053`
- date/year: 2014-10-06 / 2014
- DOI: 10.1145/2645710.2645726
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 5.0 years
- Median TA / TT / TI: 2014.0 / 2019.0 / 2019.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> Cold-start news recommendation with domain-dependent browse graph Online social networks and mash-up services create opportunities to connect different web services otherwise isolated. Specifically in the case of news, users are very much exposed to news articles while performing other activities, such as social networking or web searching. Browsing behavior aimed at the consumption of news, especially in relation to the visits coming from other domains, has been mainly overlooked in previous work. To address that, we build a BrowseGraph out of the collective browsing traces extracted from a large viewlog of Yahoo News (0.5B entries), and we define the ReferrerGraph as its subgraph induced by the sessions with the same referrer domain. The structural and temporal properties of the graph show that browsing behavior in news is highly dependent on the referrer URL of the session, in terms of type of content consumed and time of consumption. We build on this observation and propose a news recommender that addresses the cold-start problem: given a user landing on a page of the site for the first time, we aim to predict the page she will visit next. We compare 24 flavors of recommenders ...

**Articles that later form/stabilize the same representative topic**

- [2019] Neural News Recommendation with Heterogeneous User Behavior (Tfirst)
- [2019] Neural News Recommendation with Multi-Head Self-Attention (Tfirst)
- [2019] Next News Recommendation via Knowledge-Aware Sequential Model (Tfirst)
- [2019] Dynamic News Recommendation with Hierarchical Attention Network (Tfirst)
- [2020] News Recommender System: A review of recent progress, challenges, and opportunities (Tlate)
- [2020] Graph neural news recommendation with long-term and short-term interest modeling (Tlate)
- [2020] KSR: Knowledge-based Sequential News Recommendation System (Tlate)
- [2020] HyperNews: Simultaneous News Recommendation and Active-Time Prediction via a Double-Task Deep Neural Network (Tlate)
- [2020] User Modeling with Click Preference and Reading Satisfaction for News Recommendation (Tlate)
- [2020] MVL: Multi-View Learning for News Recommendation (Tlate)
- [2020] Context-aware Graph Embedding for Session-based News Recommendation (Tlate)
- [2020] News Recommendation with Topic-Enriched Knowledge Graphs (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 10: A Study of Maximum Matching on Boltzmann Machines
- work_id: `W54659213`
- date/year: 1992-01-01 / 1992
- DOI: 10.1016/b978-0-444-89488-5.50030-0
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 5.0 years
- Median TA / TT / TI: 1992.0 / 1997.0 / 1997.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> A Study of Maximum Matching on Boltzmann Machines Abstract The Boltzmann machine is one of the most popular neural network models used to cope with difficult combinatorial optimisation problems. It has been used to find near optimum solutions to such hard problems as graph partitioning and the Travelling Salesman problem. However, very little is known about the time complexity of solving combinatorial optimisation problems on Boltzmann machines. This issue is important because it will help us better understand the power of Boltzmann machines in dealing with hard problems. This paper studies the time complexity of maximum matching in a graph on Boltzmann machines. It is shown that some widely-used Boltzmann machines cannot find a maximum matching in average time polynomial in the number of nodes of the graph although there are conventional deterministic algorithms which solve the problem in polynomial time. On the other hand, this paper also shows that a simpler model of Boltzmann machines, with the “temperature” parameter fixed at some constant, can find a near maximum matching in polynomial average time.

**Articles that later form/stabilize the same representative topic**

- [2018] Remote Sensing Image Intelligent Interpretation Based on Knowledge Graph (TODlate)
- [2020] GRNet: Deep Convolutional Neural Networks based on Graph Reasoning for Semantic Segmentation (TODlate)
- [2021] Knowledge and Spatial Pyramid Distance-Based Gated Graph Attention Network for Remote Sensing Semantic Segmentation (TODlate)
- [2021] CNN-G: Convolutional Neural Network Combined With Graph for Image Segmentation With Theoretical Analysis (Tlate)
- [2021] Graph Neural Network based Scene Change Detection Using Scene Graph Embedding with Hybrid Classification Loss (TODlate)
- [2022] Semantic Segmentation for High-Resolution Remote-Sensing Images via Dynamic Graph Context Reasoning (TODlate)
- [2022] SRSG and S2SG: A Model and a Dataset for Scene Graph Generation of Remote Sensing Images From Segmentation Results (TODlate)
- [2022] Remote Sensing Scene Graph and Knowledge Graph Matching with Parallel Walking Algorithm (TODlate)
- [2023] Cross-scale Graph Interaction Network for Semantic Segmentation of Remote Sensing Images (Tlate)
- [2023] Towards Geospatial Knowledge Graph Infused Neuro-Symbolic AI for Remote Sensing Scene Understanding (Tlate)
- [2023] Improving semantic segmentation with knowledge reasoning network (Tlate)
- [2023] Introducing Semantic-Based Receptive Field into Semantic Segmentation via Graph Neural Networks (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 11: Deriving a Minimal I-map of a Belief Network Relative to a Target Ordering of its Nodes**Supported in part by the National Science Foundation under grant SES-9106440.
- work_id: `W1544151521`
- date/year: 1993-01-01 / 1993
- DOI: 10.1016/b978-1-4832-1451-1.50024-x
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 4.0 years
- Median TA / TT / TI: 1993.0 / 1997.0 / 1997.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> Deriving a Minimal I-map of a Belief Network Relative to a Target Ordering of its Nodes**Supported in part by the National Science Foundation under grant SES-9106440. This paper identifies and solves a new optimization problem: Given a belief network (BN) and a target ordering on its variables, how can we efficiently derive its minimal I-map whose arcs are consistent with the target ordering? We present three solutions to this problem, all of which lead to directed acyclic graphs based on the original BN's recursive basis relative to the specified ordering (such a DAG is sometimes termed the boundary DAG drawn from the given BN relative to the said ordering [5]). Along the way, we also uncover an important general principal about arc reversals: when reordering a BN according to some target ordering, (while attempting to minimize the number of arcs generated), the sequence of arc reversals should follow the topological ordering induced by the original belief network's arcs to as great an extent as possible. These results promise to have a significant impact on the derivation of consensus models, as well as on other algorithms that require the reconfiguration and/or combination of BN...

**Articles that later form/stabilize the same representative topic**

- [1997] Structure of the high-order Boltzmann machine from independence maps (Tlate)
- [1998] Temporally invariant junction tree for inference in dynamic bayesian network (Tlate)
- [2001] The Effects of Disregarding Test Characteristics in Probabilistic Networks (Tlate)
- [2004] Efficient probabilistic reasoning in BNs with mutual exclusion and context-specific independence (Tlate)
- [2004] <i>Bayesian Networks and Decision Graphs</i> by Finn V. Jensen, Springer, 268 pp., £64.95, ISBN 0-387-95259-4 (Tlate)
- [2004] Revising Markov boundary for multiagent probabilistic inference (Tlate)
- [2005] A New Singly Connected Network Classifier based on Mutual Information (Tlate)
- [2005] PREPROCESSING RULES FOR TRIANGULATION OF PROBABILISTIC NETWORKS* (Tlate)
- [2005] Polytope Propagation on Graphs (Tlate)
- [2006] Triangulation of Bayesian Networks Using an Adaptive Genetic Algorithm (Tlate)
- [2006] Iterative Multiagent Probabilistic Inference (Tlate)
- [2007] Composable Markov Building Blocks (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.

## Candidate 12: Deriving an Effective Hypergraph Model for Point of Interest Recommendation
- work_id: `W2404337210`
- date/year: 2015-01-01 / 2015
- DOI: 10.1007/978-3-319-25159-2_71
- Agreement: 9/9 models classify it as `TOAfirst`
- Anticipation: TT - TA ≈ 3.0 years
- Median TA / TT / TI: 2015.0 / 2018.0 / 2018.0
- Representative model: `all_mpnet_base_v2`
- Label counts across models: `{'TOAfirst': 9}`

**Article excerpt**

> Deriving an Effective Hypergraph Model for Point of Interest Recommendation Point of interest (POI) recommendation on Location Based Social Networks (LBSN) is challenging as the data available for predicting the next point of interest is highly sparse. Addressing the sparsity issue becomes one of the keys to achieve accurate POI recommendation. A promising approach is to explore various types of relevant information carried by the network, e.g, network structures, spatial-temporal information and relations. In this paper, we put forward a hypergraph model to incorporate the higher-order relations of LBSNs for POI recommendation. Accordingly, we propose a hypergraph random walk (HRW) to be applied to such a complex hypergraph. The steady state distribution gives our derived recommendation on venues for each user. Experiments based on a real data set collected from Foursquare have been conducted to evaluate the efficiency and effectiveness of our proposed model with promising results obtained.

**Articles that later form/stabilize the same representative topic**

- [2018] Exploiting POI-Specific Geographical Influence for Point-of-Interest Recommendation (Tfirst)
- [2018] Friend Recommendation in Location-Based Social Networks via Deep Pairwise Learning (Tfirst)
- [2018] Recommendation of Points-of-Interest Using Graph Embeddings (Tfirst)
- [2018] Point-of-Interest Recommendation (Tfirst)
- [2018] Next Point-of-Interest Recommendation with Temporal and Multi-level Context Attention (Tfirst)
- [2018] TCENR: A Hybrid Neural Recommender for Location Based Social Networks (Tfirst)
- [2019] Deep Neural Model for Point-of-Interest Recommendation Fused with Graph Embedding Representation (Tlate)
- [2019] Next POI Recommendation via Graph Embedding Representation From H-Deepwalk on Hybrid Network (Tlate)
- [2019] HRec: Heterogeneous Graph Embedding-Based Personalized Point-of-Interest Recommendation (Tlate)
- [2019] Spatiotemporal Representation Learning for Translation-Based POI Recommendation (Tlate)
- [2019] POI Representation Learning by a Hybrid Model (Tlate)
- [2019] Geo-ALM: POI Recommendation by Fusing Geographical Information and Adversarial Learning Mechanism (Tlate)

**Manual validation questions**

- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?
- Is the article really before topic creation, not merely a late integration artifact?
- Do the later topic articles confirm that the concept became a coherent research direction?
- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.
