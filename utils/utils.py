import os
import numpy as np
import pandas as pd
import seaborn as sns
import networkx as nx
from scipy.stats import entropy
import matplotlib.pyplot as plt
from itertools import combinations
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Optional, Any
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_selection import mutual_info_classif
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer

class TextFailureModeAnalyzer:
    def __init__(
        self,
        df: pd.DataFrame,
        text_columns: Tuple[str, ...] = ("description", "part_names"),
        label_col: str = "failure_mode"
    ):
        """
        Initializes the TextFailureModeAnalyzer with the provided DataFrame and configuration.

        Args:
            df (pd.DataFrame): The input DataFrame containing the data to be processed.
            text_columns (Tuple[str, ...], optional): Names of the columns in the DataFrame that contain text data (default is ("description", "part_names")).
            label_col (str, optional): Name of the column in the DataFrame that contains the label or target variable (default is "failure_mode").
        """
        self.df = df.copy()
        self.text_columns = text_columns
        self.label_col = label_col

    def _get_vectorized_text_and_terms(
        self,
        concat_parts: bool = False,
        ngram_range: Tuple[int, int] = (2, 3),
        min_df: int = 5,
        binary: bool = True,
    ):
        """
        Helper to vectorize text and return (X, terms, term_index).
        """
        text = self._prepare_text_column(concat_parts=concat_parts)
        vec = CountVectorizer(
            ngram_range=ngram_range,
            min_df=min_df,
            binary=binary,
            stop_words="english",
        )
        X = vec.fit_transform(text)
        terms = np.array(vec.get_feature_names_out())
        term_index = {t: i for i, t in enumerate(terms)}
        return X, terms, term_index

    def _build_cooccurrence_graph(
        self,
        concat_parts: bool = False,
        ngram_range: Tuple[int, int] = (2, 3),
        min_df: int = 5,
        min_edge: int = 3,
        binary: bool = True,
        return_terms: bool = False,
    ):
        """
        Helper to build a term–term co-occurrence graph from vectorized text.

        Returns:
            G: networkx.Graph with edge weight = #tickets sharing the two terms
            terms: np.ndarray of term strings (if return_terms=True)
            term_index: dict mapping term to index (if return_terms=True)
            X: sparse matrix (if return_terms=True)
        """
        X, terms, term_index = self._get_vectorized_text_and_terms(
            concat_parts=concat_parts, ngram_range=ngram_range, min_df=min_df, binary=binary
        )
        co_mat = (X.T @ X).astype(np.int32)
        co_mat.setdiag(0)
        rows, cols = co_mat.nonzero()
        weights = co_mat.data

        G = nx.Graph()
        for i, j, w in zip(rows, cols, weights):
            if w >= min_edge and i < j:
                G.add_edge(terms[i], terms[j], weight=int(w))
        if return_terms:
            return G, terms, term_index, X
        return G

    def term_cooccurrence_graph(
        self,
        concat_parts: bool = False,
        ngram_range: Tuple[int, int] = (2, 3),
        min_df: int = 5,
        min_edge: int = 3,
        top_k_central: int = 30,
        plot: bool = False,
        fig_name: str = "img/term_graph.png",
    ) -> Tuple[nx.Graph, pd.DataFrame, Dict[int, List[str]]]:
        """
        Build a term–term co-occurrence graph and return:
        - G ........ networkx.Graph with edge weight = #tickets sharing the two terms
        - stats_df . DataFrame with degree & betweenness for the top-k central terms
        - comms .... dict {community_id: [terms]} using greedy modularity
        """
        G, terms, _, _ = self._build_cooccurrence_graph(
            concat_parts=concat_parts, ngram_range=ngram_range, min_df=min_df, min_edge=min_edge, binary=True, return_terms=True
        )

        # --- 4. Centrality scores ---------------------------------------------
        deg = dict(G.degree(weight="weight"))
        btw = nx.betweenness_centrality(G, weight="weight", normalized=True)
        stats_df = (
            pd.DataFrame({
                "ngram": list(G.nodes),
                "degree": pd.Series(deg),
                "betweenness": pd.Series(btw),
            })
            .sort_values("betweenness", ascending=False)
            .head(top_k_central)
            .reset_index(drop=True)
        )

        # --- 5. Community detection -------------------------------------------
        comm_gen = nx.algorithms.community.greedy_modularity_communities(G, weight="weight")
        communities = {i: sorted(list(c)) for i, c in enumerate(comm_gen)}

        # --- 6. Optional quick plot -------------------------------------------
        if plot:
            os.makedirs("img", exist_ok=True)
            pos = nx.spring_layout(G, k=0.25, seed=42)
            plt.figure(figsize=(10, 8))
            nx.draw_networkx_nodes(G, pos,
                                   node_size=[deg[n]*10 for n in G.nodes],
                                   node_color="steelblue", alpha=0.7)
            nx.draw_networkx_edges(G, pos,
                                   width=[G[u][v]["weight"]*0.1 for u, v in G.edges],
                                   alpha=0.3)
            nx.draw_networkx_labels(G, pos, font_size=8)
            plt.axis("off")
            plt.title("Term–Term Co-occurrence Graph")
            plt.tight_layout()
            plt.savefig(fig_name, dpi=300)
            plt.close()

        return G, stats_df, communities

    def community_sanity_checks(
        self,
        concat_parts: bool = False,
        ngram_range: Tuple[int, int] = (2, 3),
        min_df: int = 5,
        min_edge: int = 3,
        binary: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Run the three sanity metrics:
        1.  Intra-community mean Mutual Information (MI) w.r.t. dominant mode
        2.  Community purity  (= % of tickets in dominant mode)
        3.  Jaccard overlap between ticket sets of communities
        """
        G, terms, term_index, X = self._build_cooccurrence_graph(
            concat_parts=concat_parts, ngram_range=ngram_range, min_df=min_df, min_edge=min_edge, binary=binary, return_terms=True
        )

        comms = nx.algorithms.community.greedy_modularity_communities(G, weight="weight")
        n_comms = len(comms)

        # ---------- pre-compute MI for *every* mode once ------------------
        mi_cache: Dict[str, np.ndarray] = {}
        modes = self.df[self.label_col].unique()
        for mode in modes:
            y_bin = (self.df[self.label_col] == mode).astype(int).values
            mi_cache[mode] = mutual_info_classif(
                X, y_bin, discrete_features=True, random_state=42
            )

        # ---------- containers -------------------------------------------
        mi_rows, purity_rows = [], []
        doc_sets: Dict[int, set] = {}

        # ---------- metric per community ---------------------------------
        for cid, comm in enumerate(comms):
            comm_terms = [t for t in comm]
            idx_terms  = np.fromiter((term_index[t] for t in comm_terms), int)
            docs_mask  = (X[:, idx_terms].sum(axis=1) > 0).A1
            docs_idx   = set(np.where(docs_mask)[0])
            doc_sets[cid] = docs_idx
            if not docs_idx:
                continue

            # dominant mode & purity
            mode_counts = self.df.loc[list(docs_idx), self.label_col].value_counts()
            dominant = mode_counts.idxmax()
            purity   = mode_counts.max() / mode_counts.sum()

            # intra-community MI mean
            intra_mi = mi_cache[dominant][idx_terms].mean()

            mi_rows.append(
                dict(
                    community_id=cid,
                    dominant_mode=dominant,
                    intra_mi_avg=intra_mi,
                    n_terms=len(comm_terms),
                    n_docs=len(docs_idx),
                )
            )
            purity_rows.append(
                dict(
                    community_id=cid,
                    dominant_mode=dominant,
                    purity=purity,
                    n_docs=len(docs_idx),
                )
            )

        mi_df    = pd.DataFrame(mi_rows).sort_values("community_id").reset_index(drop=True)
        purity_df = pd.DataFrame(purity_rows).sort_values("community_id").reset_index(drop=True)

        # ---------- inter-community Jaccard overlap -----------------------
        overlap = pd.DataFrame(
            np.zeros((n_comms, n_comms)),
            index=[f"C{c}" for c in range(n_comms)],
            columns=[f"C{c}" for c in range(n_comms)],
        )
        for i in range(n_comms):
            for j in range(i, n_comms):
                a, b = doc_sets[i], doc_sets[j]
                jac = len(a & b) / len(a | b) if (a or b) else 0.0
                overlap.iat[i, j] = overlap.iat[j, i] = jac

        return mi_df, purity_df, overlap

    def plot_dual_text_length_distribution(self, analysis_type='word', bins=50):
        """
        Plot a 1x2 grid of text length distributions for 'description' and 'part_names'.

        Parameters:
        - df: pandas DataFrame
        - analysis_type: 'sentence', 'word', or 'char'
        - bins: int or sequence, number of bins for histogram
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        columns = ['description', 'part_names']
        titles = ['Description', 'Spare Parts']

        for i, (col, title_prefix) in enumerate(zip(columns, titles)):
            if analysis_type == 'sentence':
                counts = self.df[col].str.count(r'[.!?]') + 1
                xlabel = 'Number of Sentences'
                title = f'{title_prefix}: Sentence Count Distribution'
                plot_bins = range(1, counts.max() + 2)
            elif analysis_type == 'word':
                counts = self.df[col].str.split().str.len()
                xlabel = 'Number of Words'
                title = f'{title_prefix}: Word Count Distribution'
                plot_bins = bins
            elif analysis_type == 'char':
                counts = self.df[col].str.len()
                xlabel = 'Number of Characters'
                title = f'{title_prefix}: Character Count Distribution'
                plot_bins = bins
            else:
                raise ValueError("analysis_type must be 'sentence', 'word', or 'char'")

            # Calculate 2.5th and 97.5th percentiles for central 95%
            lower, upper = np.percentile(counts.dropna(), [2.5, 97.5])

            axes[i].hist(counts, bins=plot_bins, color='skyblue', edgecolor='black')
            axes[i].axvspan(lower, upper, color='orange', alpha=0.3, label='Central 95%')
            axes[i].set_title(title)
            axes[i].set_xlabel(xlabel)
            axes[i].set_ylabel('Number of Work Orders')
            axes[i].legend()

        plt.tight_layout()
        plt.show()

    def _prepare_text_column(
        self,
        concat_parts: bool = False,
        remove_outliers: bool = False,
        outlier_percentile: float = 97.5
    ) -> pd.Series:
        """
        Prepares the text column for analysis by concatenating parts and removing outliers if specified.

        Args:
            concat_parts (bool, optional): Whether to concatenate all text parts into a single string. Defaults to False.
            remove_outliers (bool, optional): Whether to remove outliers based on text length. Defaults to False.
            outlier_percentile (float, optional): The percentile threshold for identifying outliers. Defaults to 97.5.

        Returns:
            pd.Series: The prepared text column.
        """
        df = self.df.copy()
        if remove_outliers:
            combo = df[list(self.text_columns)].apply(
                lambda r: " ".join(
                    [" ".join(x) if isinstance(x, list) else str(x) for x in r]
                ),
                axis=1,
            )
            L = combo.str.len()
            low, hi = np.percentile(L, [100 - outlier_percentile, outlier_percentile])
            df = df[(L >= low) & (L <= hi)]

        if concat_parts:
            return df[list(self.text_columns)].apply(
                lambda r: " ".join(
                    [" ".join(x) if isinstance(x, list) else str(x) for x in r]
                ),
                axis=1,
            )
        col = self.text_columns[0]
        return df[col].apply(lambda x: " ".join(x) if isinstance(x, list) else str(x))

    def kl_divergence_vs_threshold(
        self,
        word_count_col: str = "spare_parts_word_count",
        thresholds: Optional[np.ndarray] = None,
        logger: Optional[Any] = None
    ):
        """
        Calculates the KL divergence between the outlier and overall failure mode distributions.

        Args:
            word_count_col (str, optional): The name of the column containing word counts. Defaults to "spare_parts_word_count".
            thresholds (Optional[np.ndarray], optional): The thresholds to use for identifying outliers. Defaults to None.
            logger (Optional[Any], optional): A logger object for logging information. Defaults to None.
        """
        if thresholds is None:
            thresholds = np.arange(0.7, 0.99, 0.01)
        kl_values = []
        valid_thresholds = []

        df = self.df
        orig_dist = df[self.label_col].value_counts(normalize=True).sort_index()
        orig_dist += 1e-8
        orig_dist /= orig_dist.sum()

        if logger:
            logger.info("Calculating KL divergence for thresholds: %s", thresholds)

        for t in thresholds:
            threshold = df[word_count_col].quantile(t)
            outliers = df[df[word_count_col] > threshold]
            if outliers.empty:
                continue
            outlier_dist = outliers[self.label_col].value_counts(normalize=True).reindex(orig_dist.index, fill_value=0)
            outlier_dist += 1e-8
            outlier_dist /= outlier_dist.sum()
            kl = entropy(outlier_dist, orig_dist)
            kl_values.append(kl)
            valid_thresholds.append(t * 100)
            if logger:
                logger.info("Threshold: %.2f%%, KL Divergence: %.4f", t * 100, kl)

        plt.figure(figsize=(10, 6))
        plt.plot(valid_thresholds, kl_values, marker='o', linestyle='-')
        plt.xlabel('Spare Parts Word Count Threshold (%)')
        plt.ylabel('KL Divergence (Outliers vs. Overall)')
        plt.suptitle('KL Divergence between Outlier and Overall Failure Mode Distribution')
        plt.title("Threshold: Outliers are rows with spare parts word count above the Nth percentile", fontsize=10, y=1.02)
        plt.grid(True)
        plt.show()

    def tfidf_terms_by_class(
        self,
        remove_outliers: bool = False,
        outlier_percentile: float = 95,
        concat_parts: bool = False,
        max_features: int = 1000,
        top_n: int = 10
    ) -> Dict[str, List[Tuple[str, float]]]:
        """
        Extracts TF-IDF terms by class from the DataFrame.

        Args:
            remove_outliers (bool, optional): Whether to remove outliers based on word count. Defaults to False.
            outlier_percentile (float, optional): The percentile to use for identifying outliers. Defaults to 95.
            concat_parts (bool, optional): Whether to concatenate description and part names. Defaults to False.
            max_features (int, optional): The maximum number of features to consider for TF-IDF. Defaults to 1000.
            top_n (int, optional): The number of top terms to return for each class. Defaults to 10.

        Returns:
            Dict[str, List[Tuple[str, float]]]: A dictionary mapping class labels to their top TF-IDF terms.
        """
        # Make a copy of the DataFrame to avoid modifying the original
        df = self.df.copy()
        # Compute word count for 'part_names' column (assumes space-separated string or list)
        df['spare_parts_word_count'] = df['part_names'].fillna('').apply(lambda x: len(x.split()))
        # Optionally remove outliers based on word count percentile
        if remove_outliers:
            threshold = df['spare_parts_word_count'].quantile(outlier_percentile / 100)
            df = df[df['spare_parts_word_count'] <= threshold]
        # Drop rows with missing descriptions
        df = df[df['description'].notnull()]
        # Fill missing part_names with empty string
        df['part_names'] = df['part_names'].fillna('')
        # Concatenate description and part_names if requested
        if concat_parts:
            df['input_text'] = df.apply(
            lambda row: f"desc: {row['description']} parts: {row['part_names']}", axis=1)
        else:
            df['input_text'] = df['description']
        # Prepare the text corpus and labels for vectorization
        corpus = df['input_text'].tolist()
        labels = df[self.label_col].tolist()
        # Fit a TF-IDF vectorizer on the corpus
        vectorizer = TfidfVectorizer(max_features=max_features, stop_words='english', sublinear_tf=True)
        X = vectorizer.fit_transform(corpus)
        feature_names = np.array(vectorizer.get_feature_names_out())
        # Group row indices by class label
        class_indices = defaultdict(list)
        for idx, label in enumerate(labels):
            class_indices[label].append(idx)
        results = {}
        # For each class, compute the mean TF-IDF vector and extract top terms
        for label, indices in class_indices.items():
            class_matrix = X[indices].mean(axis=0).A1
            top_indices = class_matrix.argsort()[::-1][:top_n]
            top_terms = [(feature_names[i], class_matrix[i]) for i in top_indices]
            results[label] = top_terms
        return results

    def plot_top_terms_by_class(
        self,
        tfidf_dict: Dict[str, List[Tuple[str, float]]],
        top_n: int = 10,
        max_classes: int = 6
    ):
        """
        Plot the top TF-IDF terms for each class.

        Args:
            tfidf_dict (Dict[str, List[Tuple[str, float]]]): A dictionary mapping class labels to their top TF-IDF terms.
            top_n (int, optional): The number of top terms to plot for each class. Defaults to 10.
            max_classes (int, optional): The maximum number of classes to plot. Defaults to 6.
        """
        sns.set(style="whitegrid")
        class_count = 0
        for failure_mode, terms in tfidf_dict.items():
            if class_count >= max_classes:
                break
            terms = terms[:top_n]
            words, scores = zip(*terms)
            plt.figure(figsize=(8, 4))
            sns.barplot(x=scores, y=words, palette="viridis")
            plt.title(f"Top {top_n} TF-IDF Terms for: {failure_mode}")
            plt.xlabel("TF-IDF Score")
            plt.ylabel("Term")
            plt.tight_layout()
            plt.show()
            class_count += 1

    def compare_top_terms_by_failure_mode(
        self,
        failure_mode: str,
        k: int = 10,
        outlier_percentile: float = 95,
        max_features: int = 1000,
        plot: bool = True
    ) -> pd.DataFrame:
        """
        Compare the top TF-IDF terms for a specific failure mode across different scenarios.

        Args:
            failure_mode (str): The failure mode to analyze.
            k (int, optional): The number of top terms to retrieve. Defaults to 10.
            outlier_percentile (float, optional): The percentile to use for outlier removal. Defaults to 95.
            max_features (int, optional): The maximum number of features to consider. Defaults to 1000.
            plot (bool, optional): Whether to plot the results. Defaults to True.

        Returns:
            pd.DataFrame: A DataFrame containing the top TF-IDF terms for the specified failure mode.
        """
        # Define different scenarios for extracting top TF-IDF terms
        scenarios = [
            {"remove_outliers": False, "concat_parts": False, "label": "desc_only_all"},
            {"remove_outliers": True,  "concat_parts": False, "label": "desc_only_no_outliers"},
            {"remove_outliers": False, "concat_parts": True,  "label": "desc+parts_all"},
            {"remove_outliers": True,  "concat_parts": True,  "label": "desc+parts_no_outliers"},
        ]
        top_terms_dict = {}
        # For each scenario, compute the top TF-IDF terms for the specified failure mode
        for sc in scenarios:
            result = self.tfidf_terms_by_class(
            remove_outliers=sc["remove_outliers"],
            outlier_percentile=outlier_percentile,
            concat_parts=sc["concat_parts"],
            max_features=max_features,
            top_n=k
            )
            # Get the terms for the target failure mode, defaulting to empty if not present
            terms = result.get(failure_mode, [])
            # Store as a dictionary mapping term to score
            top_terms_dict[sc["label"]] = dict(terms)
        # Collect all unique terms across all scenarios
        all_terms = set()
        for d in top_terms_dict.values():
            all_terms.update(d.keys())
        all_terms = list(all_terms)
        # Create a DataFrame to compare term scores across scenarios
        table = pd.DataFrame(index=all_terms, columns=[sc["label"] for sc in scenarios])
        for label, d in top_terms_dict.items():
            for term in all_terms:
                table.loc[term, label] = d.get(term, 0.0)
        table = table.fillna(0.0)
        # If plot is False, return the table without plotting
        if not plot:
            return table
        # Plot the top terms for each scenario in a 2x2 grid of barplots
        fig_, axs_ = plt.subplots(2, 2, figsize=(16, 10))
        axs_ = axs_.flatten()
        for i, sc in enumerate(scenarios):
            label = sc["label"]
            # Sort terms by score and select top k
            terms_scores = sorted(top_terms_dict[label].items(), key=lambda x: -x[1])[:k]
            terms, scores = zip(*terms_scores) if terms_scores else ([], [])
            sns.barplot(x=list(scores), y=list(terms), ax=axs_[i], palette="viridis")
            axs_[i].set_title(label.replace("_", " ").title())
            axs_[i].set_xlabel("TF-IDF Score")
            axs_[i].set_ylabel("Term")
        plt.suptitle(f"Top TF-IDF Terms for Failure Mode: {failure_mode.capitalize()}", fontsize=16, y=1.03)
        plt.tight_layout()
        plt.show()
        return table

    def analyze_mutual_information_terms(
        self,
        failure_mode: str,
        text_columns: Optional[List[str]] = None,
        concat_parts: bool = False,
        remove_outliers: bool = False,
        top_k: int = 20,
        title: Optional[str] = None,
        save_dir: str = "img"
    ) -> pd.DataFrame:
        """
        Analyze mutual information terms for a specific failure mode.

        Args:
            failure_mode (str): The failure mode to analyze.
            text_columns (Optional[List[str]], optional): The text columns to use. Defaults to None.
            concat_parts (bool, optional): Whether to concatenate parts. Defaults to False.
            remove_outliers (bool, optional): Whether to remove outliers. Defaults to False.
            top_k (int, optional): The number of top terms to return. Defaults to 20.
            title (Optional[str], optional): The title for the plot. Defaults to None.
            save_dir (str, optional): The directory to save the plot. Defaults to "img".

        Returns:
            pd.DataFrame: A DataFrame containing the top mutual information terms.
        """
        # Use provided text columns or default to self.text_columns
        if text_columns is None:
            text_columns = list(self.text_columns)
        # If not concatenating parts, only use the first text column
        cols = text_columns[:1] if not concat_parts else text_columns
        df = self.df.copy()
        # Optionally remove outliers based on text length percentiles
        if remove_outliers:
            # Combine text columns into a single string for length calculation
            combined_text = df[text_columns].apply(lambda row: ' '.join(
            [str(item) for item in row if isinstance(item, str) or isinstance(item, list)]
            ), axis=1)
            lengths = combined_text.str.len()
            lower, upper = np.percentile(lengths, [2.5, 97.5])
            df = df[(lengths >= lower) & (lengths <= upper)]
        # Prepare the text column: concatenate parts or use only one column
        if concat_parts:
            df["text"] = df[text_columns].apply(lambda row: ' '.join(
            [' '.join(item) if isinstance(item, list) else str(item) for item in row]
            ), axis=1)
        else:
            col = text_columns[0]
            df["text"] = df[col].apply(lambda x: ' '.join(x) if isinstance(x, list) else str(x))
        # Create a binary target: 1 if row matches the failure_mode, else 0
        df["target"] = (df[self.label_col] == failure_mode).astype(int)
        # Vectorize the text using binary (presence/absence) count vectorizer
        vectorizer = CountVectorizer(binary=True)
        X = vectorizer.fit_transform(df["text"])
        y = df["target"]
        # Compute mutual information between each term and the target
        mi = mutual_info_classif(X, y, discrete_features=True, random_state=42)
        terms = np.array(vectorizer.get_feature_names_out())
        # Build a DataFrame of terms and their mutual information scores, sorted
        mi_df = pd.DataFrame({"term": terms, "mutual_info": mi}).sort_values(by="mutual_info", ascending=False).head(top_k)
        # Ensure the save directory exists
        os.makedirs(save_dir, exist_ok=True)
        # Plot the top-k mutual information terms as a horizontal bar chart
        plt.figure(figsize=(10, 6))
        plt.barh(mi_df["term"][::-1], mi_df["mutual_info"][::-1])
        plt.xlabel("Mutual Information")
        plt.ylabel("Term")
        plt.title(title or f"Top {top_k} informative terms for failure mode '{failure_mode}'")
        plt.tight_layout()
        # Save the plot to file
        fname = os.path.join(save_dir, f"mutual_info_{failure_mode.replace(' ', '_').replace('/', '_')}.png")
        plt.savefig(fname)
        plt.close()
        # Return the DataFrame of top terms and their MI scores
        return mi_df.reset_index(drop=True)

    @staticmethod
    def merge_failure_mode_dfs(failure_mode_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Merge multiple DataFrames containing mutual information scores for different failure modes.

        Args:
            failure_mode_dict (Dict[str, pd.DataFrame]): A dictionary where keys are failure modes and values are DataFrames with 'term' and 'mutual_info' columns.

        Returns:
            pd.DataFrame: A merged DataFrame with terms as index and mutual information scores for each failure mode as columns.
        """
        merged = None
        for mode, df in failure_mode_dict.items():
            df = df[['term', 'mutual_info']].copy()
            df = df.rename(columns={'mutual_info': mode})
            if merged is None:
                merged = df
            else:
                merged = pd.merge(merged, df, on='term', how='outer')
        return merged.set_index('term').fillna(0)

    def boot_mi(self, b: int = 30):
        """
        Bootstrap the mutual information analysis.

        Args:
            b (int, optional): Number of bootstrap samples. Defaults to 30.

        Returns:
            pd.DataFrame: A DataFrame containing the modal top terms for each failure mode.
            pd.DataFrame: A DataFrame with counts and consistency for each top term per failure mode.
        """
        ranks = []
        for i in range(b):
            print(f"Bootstrap iteration {i + 1}/{b}")
            samp = self.df.sample(frac=0.8, replace=True)
            old_df = self.df
            self.df = samp
            try:
                ranks.append(self.analyze_ngram_mi_multi(top_k=20).idxmax())
            finally:
                self.df = old_df

        # Create DataFrame of all top terms per bootstrap
        ranks_df = pd.DataFrame(ranks)
        # Count occurrences of each top term per failure mode
        counts = {}
        for col in ranks_df.columns:
            term_counts = ranks_df[col].value_counts()
            counts[col] = term_counts

        # Build consistency DataFrame
        consistency_data = []
        for mode, term_counts in counts.items():
            for term, count in term_counts.items():
                consistency = count / b
                consistency_data.append({
                    "failure_mode": mode,
                    "term": term,
                    "count": count,
                    "consistency": consistency
                })
        consistency_df = pd.DataFrame(consistency_data).sort_values(
            ["failure_mode", "count"], ascending=[True, False]
        ).reset_index(drop=True)

        # Modal top term per mode
        modal_terms = ranks_df.mode().T

        return modal_terms, consistency_df

    @staticmethod
    def plot_heatmap(
        data: pd.DataFrame,
        title: Optional[str] = None,
        figsize: Tuple[int, int] = (16, 16),
        cmap: str = "coolwarm",
        annot: bool = False,
        fmt: str = ".2f",
        cbar: bool = True,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        avg_threshold: Optional[float] = None
    ):
        """
        Plot a heatmap of the mutual information scores.

        Args:
            data (pd.DataFrame): A DataFrame containing mutual information scores.
            title (Optional[str], optional): The title of the plot. Defaults to None.
            figsize (Tuple[int, int], optional): The size of the figure. Defaults to (16, 16).
            cmap (str, optional): The colormap to use. Defaults to "coolwarm".
            annot (bool, optional): Whether to annotate the heatmap with values. Defaults to False.
            fmt (str, optional): The format for the annotations. Defaults to ".2f".
            cbar (bool, optional): Whether to show the colorbar. Defaults to True.
            xlabel (Optional[str], optional): The label for the x-axis. Defaults to None.
            ylabel (Optional[str], optional): The label for the y-axis. Defaults to None.
            avg_threshold (Optional[float], optional): The average threshold for displaying terms. Defaults to None.
        """
        plot_data = data.copy()
        if avg_threshold is not None:
            plot_data = plot_data[plot_data.mean(axis=1) >= avg_threshold]
        plt.figure(figsize=figsize)
        sns.heatmap(plot_data, cmap=cmap, annot=annot, fmt=fmt, cbar=cbar)
        if title:
            plt.title(title, size=24)
        if xlabel:
            plt.xlabel(xlabel)
        if ylabel:
            plt.ylabel(ylabel)
        plt.yticks(fontsize=10)
        plt.tight_layout()
        plt.show()

    def analyze_ngram_mi_multi(
        self,
        concat_parts: bool = False,
        remove_outliers: bool = False,
        ngram_range: Tuple[int, int] = (2, 3),
        min_df: int = 3,
        binary: bool = True,
        top_k: int = 20,
        plot_heatmap: bool = True,
        fig_name: str = "img/mi_heatmap.png"
    ) -> pd.DataFrame:
        """
        Analyze n-gram mutual information scores for different failure modes.

        Args:
            concat_parts (bool, optional): Whether to concatenate text parts. Defaults to False.
            remove_outliers (bool, optional): Whether to remove outliers. Defaults to False.
            ngram_range (Tuple[int, int], optional): The range of n-grams to consider. Defaults to (2, 3).
            min_df (int, optional): The minimum document frequency for n-grams. Defaults to 3.
            binary (bool, optional): Whether to use binary term occurrence. Defaults to True.
            top_k (int, optional): The number of top n-grams to return. Defaults to 20.
            plot_heatmap (bool, optional): Whether to plot a heatmap of the results. Defaults to True.
            fig_name (str, optional): The filename for saving the heatmap. Defaults to "img/mi_heatmap.png".

        Returns:
            pd.DataFrame: A DataFrame containing the mutual information scores.
        """
        # Make a copy of the DataFrame to avoid modifying the original
        df = self.df.copy()

        # Optionally remove outliers based on text length percentiles
        if remove_outliers:
            # Concatenate all text columns into a single string for each row
            combo = df[list(self.text_columns)].apply(
            lambda r: " ".join(
                [" ".join(x) if isinstance(x, list) else str(x) for x in r]
            ),
            axis=1,
            )
            # Calculate the length of each combined text
            L = combo.str.len()
            # Determine lower and upper percentile thresholds
            low, hi = np.percentile(L, [2.5, 97.5])
            # Filter out rows outside the percentile thresholds
            df = df[(L >= low) & (L <= hi)]

        # Prepare the text column: concatenate parts or use only one column
        if concat_parts:
            # Concatenate all text columns into a single string for each row
            df["text"] = df[list(self.text_columns)].apply(
            lambda r: " ".join(
                [" ".join(x) if isinstance(x, list) else str(x) for x in r]
            ),
            axis=1,
            )
        else:
            # Use only the first text column, joining lists if necessary
            col = self.text_columns[0]
            df["text"] = df[col].apply(lambda x: " ".join(x) if isinstance(x, list) else str(x))

        # Initialize the CountVectorizer for n-gram extraction
        vect = CountVectorizer(
            binary=binary,
            ngram_range=ngram_range,
            min_df=min_df,
            stop_words="english",
        )
        # Fit and transform the text data to get the document-term matrix
        X = vect.fit_transform(df["text"])
        # Get the list of n-gram feature names
        terms = np.array(vect.get_feature_names_out())
        # Get the sorted list of unique failure modes
        modes = sorted(df[self.label_col].unique())
        # Initialize a DataFrame to store mutual information scores for each n-gram and mode
        mi_table = pd.DataFrame({"ngram": terms}).set_index("ngram")

        # For each failure mode, compute mutual information scores
        for mode in modes:
            # Create a binary target: 1 if row matches the mode, else 0
            y_bin = (df[self.label_col] == mode).astype(int)
            # Compute mutual information between each n-gram and the binary target
            mi_table[mode] = mutual_info_classif(
            X, y_bin, discrete_features=True, random_state=42
            )

        # If top_k is specified, keep only the top_k n-grams per mode (union across modes)
        if top_k:
            keep = pd.unique(
            np.concatenate([
                mi_table[col].nlargest(top_k).index.values
                for col in mi_table.columns
            ])
            )
            mi_table = mi_table.loc[keep]

        # Optionally plot a heatmap of the mutual information scores
        if plot_heatmap:
            os.makedirs("img", exist_ok=True)
            plt.figure(figsize=(1 + len(modes) * 1.2, 0.3 * len(mi_table)))
            sns.heatmap(
            mi_table.fillna(0),
            cmap="viridis",
            linewidths=.3,
            linecolor="grey",
            cbar_kws={"label": "Mutual Information"},
            )
            plt.title("Mutual Information • n-grams × Failure Modes")
            plt.tight_layout()
            plt.savefig(fig_name)
            plt.close()

        # Return the mutual information table, sorted by n-gram index
        return mi_table.sort_index()

    def mode_similarity_map(
        self,
        concat_parts: bool = False,
        ngram_range: Tuple[int, int] = (1, 3),
        min_df: int = 3,
        plot: bool = True,
        fig_name: str = "img/mode_similarity.png"
    ) -> pd.DataFrame:
        """
        Compute a mode similarity map based on TF-IDF vectors.

        Args:
            concat_parts (bool, optional): Whether to concatenate text parts. Defaults to False.
            ngram_range (Tuple[int, int], optional): The n-gram range for TF-IDF. Defaults to (1, 3).
            min_df (int, optional): Minimum document frequency for TF-IDF. Defaults to 3.
            plot (bool, optional): Whether to plot the similarity map. Defaults to True.
            fig_name (str, optional): File name for saving the plot. Defaults to "img/mode_similarity.png".

        Returns:
            pd.DataFrame: A DataFrame containing the mode similarity scores.
        """
        text = self._prepare_text_column(concat_parts=concat_parts)
        tfidf = TfidfVectorizer(min_df=min_df, ngram_range=ngram_range,
                                stop_words="english").fit_transform(text)
        modes = sorted(self.df[self.label_col].unique())
        mode_vecs = np.vstack(
            [tfidf[self.df[self.label_col].values == m].mean(axis=0).A1 for m in modes]
        )
        sim = cosine_similarity(mode_vecs)
        sim_df = pd.DataFrame(sim, index=modes, columns=modes)
        if plot:
            os.makedirs("img", exist_ok=True)
            plt.figure(figsize=(len(modes)*.6, len(modes)*.6))
            sns.heatmap(
                sim_df,
                cmap="mako",
                annot=True,
                fmt=".1f",
                annot_kws={"size": 7},
                cbar_kws={"label": "cosine similarity"}
            )
            plt.title("Mode-to-Mode Vocabulary Similarity")
            plt.tight_layout()
            plt.savefig(fig_name)
            plt.close()
        return sim_df
