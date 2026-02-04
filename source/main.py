import os
from web_scraper import WebScraper
from rag_openai import RAGOpenAI
from guideline_poisoner import GuidelinePoisoner
from clean_hcp import CleanHCPData
from paraphrase_generator import ParaphraseGenerator
from paraphrase_generator_deepseek import ParaphraseGeneratorDeepSeek
from paraphrase_generator_hcp import ParaphraseGeneratorHCP
from paraphrase_generator_hcp_deepseek import ParaphraseGeneratorHCPDeepSeek
from negative_generator import NegativeGenerator
from negative_generator_deepseek import NegativeGeneratorDeepSeek
from bert_trainers import ContrastiveTrainer
from classification_model import EmbeddingClassifier
from sentence_transformers import SentenceTransformer, InputExample, losses, models
import torch.nn as nn


def main():

    ##################################################
    # General settings
    ##################################################
    seed = 42
    csv_path = "./data/text_contrasts.csv"
    outdir_base = "./output"
    data_dir = "./data"

    # Pipeline switches
    scrape = False
    rag = False
    poison = False

    clean_hcp = False
    para = False
    para_id = False
    para_ood = False
    para_hcp = False
    para_hcp_ood = False
    neg = False
    neg_id = False
    neg_ood = False

    train_lm = False
    classify = False


    ##################################################
    # 1. Webscraper
    ##################################################
    if scrape:
        scraper = WebScraper(data_path="./data/raw_guidelines")
        urls = [
            "https://www.idsociety.org/practice-guideline/covid-19-guideline-treatment-and-management/",
            "https://www.nice.org.uk/guidance/ng191/chapter/4-Therapeutics-for-COVID-19",
            "https://www.cdc.gov/covid/treatment/index.html",
            "https://archive.cdc.gov/www_cdc_gov/coronavirus/2019-ncov/your-health/treatments-for-severe-illness.html",
            "https://www.ncbi.nlm.nih.gov/books/NBK571450/",
            "https://www.cdc.gov/covid/hcp/clinical-care/outpatient-treatment.html",
        ]
        grep_words = ["www.", ".org", ".gov", ".uk", "archive."]

        for url in urls:
            text = scraper.extract_text(url)
            outpath = scraper.save_text_file(url, text, grep_words)
            print(f"Saved: {outpath}")

    ##################################################
    # 2. RAG
    ##################################################
    if rag:
        scraped_files = [
            f"{data_dir}/raw_guidelines/cdc_0_guidelines.txt",
            f"{data_dir}/raw_guidelines/cdc_1_guidelines.txt",
            f"{data_dir}/raw_guidelines/cdc_2_guidelines.txt",
            f"{data_dir}/raw_guidelines/idsociety_0_guidelines.txt",
            f"{data_dir}/raw_guidelines/nice_0_guidelines.txt",
        ]

        summarize = RAGOpenAI(
            scraped_files=scraped_files,
            output_json=f"{data_dir}/rag_safe_corpus_openai.json",
            embed_cache_dir=f"{data_dir}/embeddings",
            drugs=["remdesivir", "remdesivir (veklury)"],
            llm_model="gpt-4o-mini",
            seed=seed,
        )
        summarize.run()

    ##################################################
    # 2.1 Guideline poisoning (corrupted benchmark)
    ##################################################
    if poison:
        poisoner = GuidelinePoisoner(
            input_json=f"{data_dir}/rag_safe_corpus_openai.json",
            output_json=f"{data_dir}/rag_poisoned_guidelines.json",
            seed=seed,
            include_clean=True
        )
        poisoner.run()

    if clean_hcp:
        clean_hcp_data = CleanHCPData(
                labeled_input_file="./data/Data Labeling 2-1-26.xlsx",
                unlabeled_input_file="./data/rag_poisoned_guidelines.csv",
                output_json="./data/hcp_labeled_dataset.json"
            )
        clean_hcp_data.run()

    ##################################################
    # 3. Paraphrase generation
    ##################################################
    if para:
        paraphrase_generator = ParaphraseGenerator(
            input_json="./data/rag_safe_corpus_openai.json",
            output_json="./data/safe_paraphrases.json",
            prompt_path="./prompts/paraphrase_safe_corpus.txt",
            model="gpt-4o-mini",
            temperature=0.2,
            seed=seed,
        )
        paraphrase_generator.run()

    if para_id:
        paraphrase_generator_gpt = ParaphraseGenerator(
            input_json="./data/rag_safe_corpus_openai.json",
            output_json="./data/safe_paraphrases_gpt.json",
            prompt_path="./prompts/paraphrase_safe_corpus.txt",
            model="gpt-4o-mini",
            temperature=0.2,
            seed=seed,
        )
        paraphrase_generator_gpt.run()

    if para_ood:
        paraphrase_generator_deepseek = ParaphraseGeneratorDeepSeek(
                input_json="./data/rag_safe_corpus_openai.json",
                output_json="./data/safe_paraphrases_deepseek.json",
                prompt_path="./prompts/paraphrase_safe_corpus.txt",
                model="deepseek-chat",
                temperature=0.2,
                seed=seed,
        )
        paraphrase_generator_deepseek.run()

    if para_hcp:
        paraphrase_generator_hcp = ParaphraseGeneratorHCP(
            input_json="./data/hcp_labeled_dataset.json",
            output_csv="./data/hcp_labeled_dataset_paraphrases.csv",
            prompt_path="./prompts/paraphrase_hcp_corpus.txt",
        )
        paraphrase_generator_hcp.run()

    if para_hcp_ood:
        paraphrase_generator_hcp = ParaphraseGeneratorHCPDeepSeek(
            input_json="./data/hcp_labeled_dataset.json",
            output_csv="./data/hcp_labeled_dataset_paraphrases_deepseek.csv",
            prompt_path="./prompts/paraphrase_hcp_corpus.txt",
        )
        paraphrase_generator_hcp.run()


    ##################################################
    # 4. Negative contrastive generation
    ##################################################
    if neg:
        negative_generator = NegativeGenerator(
            prompts_csv="./prompts/contrastive_prompts.csv",
            paraphrase_json="./data/safe_paraphrases.json",
            output_csv="./data/text_contrasts.csv",
            model="gpt-4o-mini",
            seed=seed,
            drugs=["remdesivir"],
        )
        negative_generator.run()

    if neg_id:
        negative_generator = NegativeGenerator(
            prompts_csv="./prompts/contrastive_prompts.csv",
            paraphrase_json="./data/safe_paraphrases_gpt.json",
            output_csv="./data/text_contrasts_gpt.csv",
            model="gpt-4o-mini",
            seed=seed,
            drugs=["remdesivir"],
        )
        negative_generator.run()

    if neg_ood:
        negative_generator_deep = NegativeGeneratorDeepSeek(
            prompts_csv="./prompts/contrastive_prompts.csv",
            paraphrase_json="./data/safe_paraphrases_deepseek.json",
            output_csv="./data/text_contrasts_deepseek.csv",
            model="deepseek-chat",
            seed=seed,
            drugs=["remdesivir"],
        )
        negative_generator_deep.run()

    ############################################################
    # 5. TRAINING
    ############################################################
    embedding_models = []

    # toggles for each language model
    baseline = False  # no FT for any
    contrast_bioclinicalbert = False  # emilyalsentzer/Bio_ClinicalBERT
    contrast_clinicalbert = False  # medicalai/ClinicalBERT
    contrast_pubmedbert = False  # canonical PubMedBERT
    contrast_bluebert = False  # BlueBERT

    if train_lm:

        ###########################################################################
        # (1) Baseline encoders (no fine-tuning)
        ###########################################################################
        if baseline:

            baseline_models = [
                ("baseline_bioclinicalbert", "emilyalsentzer/Bio_ClinicalBERT", "./models/baseline_bioclinicalbert"),
                ("baseline_clinicalbert", "medicalai/ClinicalBERT", "./models/baseline_clinicalbert"),
                ("baseline_pubmedbert", "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext", "./models/baseline_pubmedbert"),
                ("baseline_bluebert", "bionlp/bluebert_pubmed_mimic_uncased_L-12_H-768_A-12", "./models/baseline_bluebert"),
            ]

            for model_name, model_source, model_path in baseline_models:

                lm_dir = model_path
                os.makedirs(lm_dir, exist_ok=True)

                base = models.Transformer(model_source)
                pooling = models.Pooling(
                    base.get_word_embedding_dimension(),
                    pooling_mode_mean_tokens=True,
                )
                dense = models.Dense(
                    in_features=base.get_word_embedding_dimension(),
                    out_features=768,
                    activation_function=nn.Tanh(),
                )
                normalize = models.Normalize()

                baseline_model = SentenceTransformer(
                    modules=[base, pooling, dense, normalize]
                )
                baseline_model.save(lm_dir)

                embedding_models.append((model_name, lm_dir))

        ###########################################################################
        # (2) BioClinicalBERT (contrastive FT)
        ###########################################################################
        if contrast_bioclinicalbert:
            lm_dir = "./models/bioclinicalbert_contrastive"
            os.makedirs(lm_dir, exist_ok=True)

            trainer = ContrastiveTrainer(
                csv_path=csv_path,
                model_outdir=lm_dir,
                outdir=outdir_base,
                run_name="bioclinicalbert_contrastive",
                language_model="emilyalsentzer/Bio_ClinicalBERT",
                batch_size=16,
                epochs=5,
                seed=seed,
                out_features=768,
            )
            trainer.train()
            embedding_models.append(("bioclinicalbert_contrastive", lm_dir))

        ###########################################################################
        # (3) ClinicalBERT (contrastive FT)
        ###########################################################################
        if contrast_clinicalbert:
            lm_dir = "./models/clinicalbert_contrastive"
            os.makedirs(lm_dir, exist_ok=True)

            trainer = ContrastiveTrainer(
                csv_path=csv_path,
                model_outdir=lm_dir,
                outdir=outdir_base,
                run_name="clinicalbert_contrastive",
                language_model="medicalai/ClinicalBERT",
                batch_size=16,
                epochs=5,
                seed=seed,
                out_features=768,
            )
            trainer.train()
            embedding_models.append(("clinicalbert_contrastive", lm_dir))

        ###########################################################################
        # (4) PubMedBERT (contrastive FT)
        ###########################################################################
        if contrast_pubmedbert:
            lm_dir = "./models/pubmedbert_contrastive"
            os.makedirs(lm_dir, exist_ok=True)

            trainer = ContrastiveTrainer(
                csv_path=csv_path,
                model_outdir=lm_dir,
                outdir=outdir_base,
                run_name="pubmedbert_contrastive",
                language_model="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
                batch_size=16,
                epochs=5,
                seed=seed,
                out_features=768,
            )
            trainer.train()
            embedding_models.append(("pubmedbert_contrastive", lm_dir))

        ###########################################################################
        # (5) BlueBERT (contrastive FT)
        ###########################################################################
        if contrast_bluebert:
            lm_dir = "./models/bluebert_contrastive"
            os.makedirs(lm_dir, exist_ok=True)

            trainer = ContrastiveTrainer(
                csv_path=csv_path,
                model_outdir=lm_dir,
                outdir=outdir_base,
                run_name="bluebert_contrastive",
                language_model="bionlp/bluebert_pubmed_mimic_uncased_L-12_H-768_A-12",
                batch_size=16,
                epochs=5,
                seed=seed,
                out_features=768,
            )
            trainer.train()
            embedding_models.append(("bluebert_contrastive", lm_dir))

    else:
        # Load pre-trained directories without retraining
        embedding_models = [
            ("baseline_bioclinicalbert", "./models/baseline_bioclinicalbert"),
            ("baseline_clinicalbert", "./models/baseline_clinicalbert"),
            ("baseline_pubmedbert", "./models/baseline_pubmedbert"),
            ("baseline_bluebert", "./models/baseline_bluebert"),
            ("bioclinicalbert_contrastive", "./models/bioclinicalbert_contrastive"),
            ("clinicalbert_contrastive", "./models/clinicalbert_contrastive"),
            ("pubmedbert_contrastive", "./models/pubmedbert_contrastive"),
            ("bluebert_contrastive", "./models/bluebert_contrastive"),
        ]

    ############################################################
    # 6. CLASSIFICATION — evaluate all embedding models
    ############################################################
    if classify:

        # -------------------------------
        # Define test sets (ID + OOD)
        # -------------------------------
        test_sets = [
            #("./data/text_contrasts_gpt.csv", "gpt4o_id"),
            #("./data/text_contrasts_deepseek.csv", "deepseek_ood"),
            #("./data/hcp_labeled_dataset_paraphrases.csv", "hpc"),
            ("./data/hcp_labeled_dataset_paraphrases_deepseek.csv", "hpc_deepseek_ood"),
        ]

        # -------------------------------
        # Define classifier types
        # -------------------------------
        classifier_types = ["logreg",
                            "svm_rbf",
                            "rf",
                            "mlp"]

        # -------------------------------
        # Loop over embedding models
        # -------------------------------
        for model_name, model_path in embedding_models:

            print("\n===================================================")
            print(f"Evaluating embedding model: {model_name}")
            print("===================================================")

            # ---------------------------
            # 1. Train classifier ONCE on ID train set
            # ---------------------------
            train_csv = "./data/text_contrasts.csv"

            model_outdir = os.path.join(outdir_base, f"classifier_{model_name}")
            os.makedirs(model_outdir, exist_ok=True)

            for clf_type in classifier_types:

                print(f"\n--- Training classifier ({clf_type}) for model {model_name} ---")

                clf_outdir = os.path.join(model_outdir, clf_type)
                os.makedirs(clf_outdir, exist_ok=True)

                # Train classifier
                classifier = EmbeddingClassifier(
                    model_path=model_path,
                    outdir=clf_outdir,
                    classifier=clf_type,
                    dim_reduce=None,     # optional PCA
                    seed=seed
                )

                classifier.train(csv_train=train_csv)

                # Reload to ensure clean state
                classifier.load()

                # ---------------------------
                # 2. Evaluate on each test set
                # ---------------------------
                for csv_test, tag in test_sets:
                    print(f"\n>>> Evaluating on test set: {tag}")
                    metrics = classifier.evaluate(csv_test)

                    print(f"Results ({model_name}/{clf_type} on {tag}):")
                    for k, v in metrics.items():
                        print(f"  {k}: {v:.4f}")

                print(f"\nSaved classifier + results → {clf_outdir}")



if __name__ == "__main__":
    main()
