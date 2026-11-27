import umap.umap_ as umap


def umap_dimention_reduction(feature_data):
    """
    Perform UMAP dimensionality reduction on the feature data (high-dimensional -> 2D).
    Args:
        feature_data (np.ndarray): Array of feature data to reduce.
    Returns:
        embedding (np.ndarray): UMAP-reduced embeddings.
    """

    reducer = umap.UMAP(compatibility_layout=True)
    # feature_data = pd.read_csv('image_embeddings_iV3_blackbg.csv')

    embedding = reducer.fit_transform(feature_data)
    # print(embedding.shape)
    return embedding

    # Save the UMAP embeddings to a CSV file
    # with open('image_embeddings_iV3_umap_blackbg.csv', 'w', newline='') as f:
    #     writer = csv.writer(f)
    #     writer.writerow(['image_id', 'embedding'])
    #     for i, e in enumerate(embedding):
    #         writer.writerow([i, e.tolist()])

    # plt.scatter(embedding[:, 0], embedding[:, 1])
    # plt.show()
