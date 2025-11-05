from sklearn.neighbors import NearestNeighbors

class Matcher:
    def __init__(self, embeddings, n_neighbors=5):
        self.nn = NearestNeighbors(n_neighbors=n_neighbors, metric='cosine')
        self.nn.fit(embeddings)

    def match(self, query_embedding):
        distances, indices = self.nn.kneighbors([query_embedding])
        return indices[0], distances[0]