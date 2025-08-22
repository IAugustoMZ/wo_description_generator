import os
import numpy as np
import pandas as pd
import seaborn as sns
import networkx as nx
from scipy.stats import entropy
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from collections import defaultdict
from sklearn.decomposition import PCA
from typing import List, Dict, Tuple, Optional, Any
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_selection import mutual_info_classif
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics import silhouette_score


# --- Refactored TextFailureModeAnalyzer for SOLID, DRY, and Pythonic code ---
class TextFailureModeAnalyzer:
    """
    Analyzer for text-based failure mode analysis, supporting clustering, feature extraction, and visualization.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        text_columns: Tuple[str, ...] = ("description", "part_names"),
        label_col: str = "failure_mode"
    ):
        """
        Initialize the analyzer with a DataFrame and configuration.
        """
        self.df = df.copy()
        self.text_columns = text_columns
        self.label_col = label_col

    # --- Generalized Text Preparation ---
    def prepare_text(
        self,
        concat_parts: bool = True,
        remove_outliers: bool = False,
        outlier_percentile: float = 97.5
    ) -> pd.Series:
        """
        Prepare text for analysis by concatenating columns and removing outliers if needed.
        """
        df = self.df.copy()
        if remove_outliers:
            combo = df[list(self.text_columns)].apply(
                lambda r: " ".join([" ".join(x) if isinstance(x, list) else str(x) for x in r]), axis=1)
            L = combo.str.len()
            low, hi = np.percentile(L, [100 - outlier_percentile, outlier_percentile])
            df = df[(L >= low) & (L <= hi)]
        if concat_parts:
            return df[list(self.text_columns)].fillna('').apply(
                lambda r: ' '.join([str(x) for x in r]), axis=1)
        col = self.text_columns[0]
        return df[col].fillna('').astype(str)

    # --- Generalized Vectorization ---
    def vectorize_text(
        self,
        text: pd.Series,
        vectorizer: Optional[Any] = None,
        **vectorizer_kwargs
    ) -> Tuple[Any, Any]:
        """
        Vectorize text using the provided vectorizer or TF-IDF by default.
        Returns (X, fitted_vectorizer).
        """
        if vectorizer is None:
            vectorizer = TfidfVectorizer(**vectorizer_kwargs)
        X = vectorizer.fit_transform(text)
        return X, vectorizer

    # --- Generalized Clustering ---
    def cluster_texts(
        self,
        concat_parts: bool = True,
        max_features: int = 1000,
        random_state: int = 42,
        plot: bool = True,
        visualization: str = "pca",
        return_model: bool = False,
        criterion: str = "bic"
    ):
        """
        Cluster work orders using TF-IDF vectorization and KMeans.
        Automatically selects number of clusters using the specified criterion.
        """
        text = self.prepare_text(concat_parts=concat_parts)
        X, vectorizer = self.vectorize_text(text, max_features=max_features, stop_words='english')
        n_clusters = self.select_kmeans_n_clusters(X, criterion=criterion, random_state=random_state, verbose=True)
        kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
        clusters = kmeans.fit_predict(X)
        result_df = self.df.copy()
        result_df['cluster'] = clusters
        if plot:
            self._plot_clusters(X, clusters, result_df, concat_parts, criterion, visualization, random_state)
        if return_model:
            return result_df, kmeans, vectorizer
        return result_df

    def select_kmeans_n_clusters(
        self,
        X,
        max_k: int = 12,
        min_k: int = 2,
        criterion: str = "bic",
        random_state: int = 42,
        verbose: bool = False
    ) -> int:
        """
        Select optimal number of clusters for KMeans using AIC, BIC, or silhouette.
        """
        n, d = X.shape
        scores = []
        ks = range(min_k, max_k + 1)
        for k in ks:
            kmeans = KMeans(n_clusters=k, random_state=random_state)
            labels = kmeans.fit_predict(X)
            inertia = kmeans.inertia_
            if criterion in ("bic", "aic"):
                ll = -0.5 * inertia
                n_params = k * d
                score = -2 * ll + (n_params * np.log(n) if criterion == "bic" else 2 * n_params)
                scores.append(score)
                if verbose:
                    print(f"k={k}, {criterion.upper()}={score:.2f}")
            elif criterion == "silhouette":
                if k == 1:
                    scores.append(-1)
                    if verbose:
                        print(f"k={k}, Silhouette=undefined")
                else:
                    sil = silhouette_score(X, labels, metric='cosine')
                    scores.append(sil)
                    if verbose:
                        print(f"k={k}, Silhouette={sil:.4f}")
            else:
                raise ValueError("criterion must be 'aic', 'bic', or 'silhouette'")
        best_k = ks[np.argmin(scores)] if criterion in ("bic", "aic") else ks[np.argmax(scores)]
        if verbose:
            print(f"Best k by {criterion.upper()}: {best_k}")
        return best_k

    # --- Generalized Cluster Plotting ---
    def _plot_clusters(
        self,
        X,
        clusters,
        result_df,
        concat_parts: bool,
        criterion: str,
        visualization: str,
        random_state: int
    ):
        """
        Plot clusters using PCA or t-SNE.
        """
        if visualization == "pca":
            reducer = PCA(n_components=2, random_state=random_state)
            coords = reducer.fit_transform(X.toarray())
            xlabel, ylabel = 'PCA Component 1', 'PCA Component 2'
            title = 'KMeans Clusters of Work Orders (TF-IDF + PCA)\n'
        elif visualization == "tsne":
            reducer = TSNE(n_components=2, random_state=random_state, init='pca', learning_rate='auto')
            coords = reducer.fit_transform(X.toarray())
            xlabel, ylabel = 't-SNE Dim 1', 't-SNE Dim 2'
            title = 'KMeans Clusters of Work Orders (TF-IDF + t-SNE)\n'
        else:
            raise ValueError("visualization must be 'pca' or 'tsne'")
        concat_info = "Concatenated Parts" if concat_parts else "Description Only"
        title += f"{concat_info} • Cluster Selection: {criterion.upper()}"
        result_df['dim1'] = coords[:, 0]
        result_df['dim2'] = coords[:, 1]
        plt.figure(figsize=(10, 7))
        scatter = plt.scatter(coords[:, 0], coords[:, 1], c=clusters, cmap='tab10', alpha=0.6)
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.colorbar(scatter, label='Cluster')
        plt.show()
    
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

    def get_vectorized_text_and_terms(
        self,
        concat_parts: bool = False,
        ngram_range: Tuple[int, int] = (2, 3),
        min_df: int = 5,
        binary: bool = True,
        vectorizer: Optional[Any] = None,
        **vectorizer_kwargs
    ):
        """
        Vectorize text and return (X, terms, term_index) using CountVectorizer or custom vectorizer.
        """
        text = self.prepare_text(concat_parts=concat_parts)
        if vectorizer is None:
            vectorizer = CountVectorizer(
                ngram_range=ngram_range,
                min_df=min_df,
                binary=binary,
                stop_words="english",
                **vectorizer_kwargs
            )
        X = vectorizer.fit_transform(text)
        terms = np.array(vectorizer.get_feature_names_out())
        term_index = {t: i for i, t in enumerate(terms)}
        return X, terms, term_index, vectorizer

    def build_cooccurrence_graph(
        self,
        concat_parts: bool = False,
        ngram_range: Tuple[int, int] = (2, 3),
        min_df: int = 5,
        min_edge: int = 3,
        binary: bool = True,
        return_terms: bool = False,
    ):
        """
        Build a term–term co-occurrence graph from vectorized text.
        Returns G, and optionally terms, term_index, X.
        """
        X, terms, term_index, _ = self.get_vectorized_text_and_terms(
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
        G, terms, _, _ = self.build_cooccurrence_graph(
            concat_parts=concat_parts, ngram_range=ngram_range, min_df=min_df, min_edge=min_edge, binary=True, return_terms=True
        )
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
        comm_gen = nx.algorithms.community.greedy_modularity_communities(G, weight="weight")
        communities = {i: sorted(list(c)) for i, c in enumerate(comm_gen)}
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

    def plot_text_length_distribution(self, column: str, analysis_type: str = 'word', bins: int = 50):
        """
        Plot the text length distribution for a specified column.

        Parameters:
        - column: str, name of the column to analyze
        - analysis_type: 'sentence', 'word', or 'char'
        - bins: int or sequence, number of bins for histogram
        """
        if column not in self.df.columns:
            raise ValueError(f"Column '{column}' not found in DataFrame.")

        if analysis_type == 'sentence':
            counts = self.df[column].astype(str).str.count(r'[.!?]') + 1
            xlabel = 'Number of Sentences'
            title = f"{column}: Sentence Count Distribution"
            plot_bins = range(1, int(counts.max()) + 2)
        elif analysis_type == 'word':
            counts = self.df[column].astype(str).str.split().str.len()
            xlabel = 'Number of Words'
            title = f"{column}: Word Count Distribution"
            plot_bins = bins
        elif analysis_type == 'char':
            counts = self.df[column].astype(str).str.len()
            xlabel = 'Number of Characters'
            title = f"{column}: Character Count Distribution"
            plot_bins = bins
        else:
            raise ValueError("analysis_type must be 'sentence', 'word', or 'char'")

        # Calculate 2.5th and 97.5th percentiles for central 95%
        lower, upper = np.percentile(counts.dropna(), [2.5, 97.5])

        plt.figure(figsize=(7, 5))
        plt.hist(counts, bins=plot_bins, color='skyblue', edgecolor='black')
        plt.axvspan(lower, upper, color='orange', alpha=0.3, label='Central 95%')
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel('Number of Work Orders')
        plt.legend()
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
        Extract top TF-IDF terms by class label.
        Returns a dict mapping class label to list of (term, score).
        """
        # Prepare text and labels
        text = self.prepare_text(concat_parts=concat_parts, remove_outliers=remove_outliers, outlier_percentile=outlier_percentile)
        labels = self.df.loc[text.index, self.label_col].tolist()
        X, vectorizer = self.vectorize_text(text, max_features=max_features, stop_words='english', sublinear_tf=True)
        feature_names = np.array(vectorizer.get_feature_names_out())
        # Group row indices by class label
        class_indices = defaultdict(list)
        for idx, label in enumerate(labels):
            class_indices[label].append(idx)
        results = {}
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
        concat_parts: bool = False,
        remove_outliers: bool = False,
        top_k: int = 20,
        title: Optional[str] = None,
        save_dir: str = "img"
    ) -> pd.DataFrame:
        """
        Analyze mutual information terms for a specific failure mode.
        Returns a DataFrame of top terms and their MI scores.
        """
        # Prepare text and binary target
        text = self.prepare_text(concat_parts=concat_parts, remove_outliers=remove_outliers)
        y = (self.df.loc[text.index, self.label_col] == failure_mode).astype(int)
        X, vectorizer = self.get_vectorized_text_and_terms(concat_parts=concat_parts, binary=True)
        X = X[text.index, :]
        mi = mutual_info_classif(X, y, discrete_features=True, random_state=42)
        terms = np.array(vectorizer.get_feature_names_out())
        mi_df = pd.DataFrame({"term": terms, "mutual_info": mi}).sort_values(by="mutual_info", ascending=False).head(top_k)
        os.makedirs(save_dir, exist_ok=True)
        plt.figure(figsize=(10, 6))
        plt.barh(mi_df["term"][::-1], mi_df["mutual_info"][::-1])
        plt.xlabel("Mutual Information")
        plt.ylabel("Term")
        plt.title(title or f"Top {top_k} informative terms for failure mode '{failure_mode}'")
        plt.tight_layout()
        fname = os.path.join(save_dir, f"mutual_info_{failure_mode.replace(' ', '_').replace('/', '_')}.png")
        plt.savefig(fname)
        plt.close()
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
