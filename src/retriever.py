
def get_retriever(
    vector_store,
    search_type: str = "similarity",
    top_k: int = 3,
    fetch_k: int = 20,
    lambda_mult: float = 0.5
):

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if search_type == "similarity":

        search_kwargs = {
            "k": top_k
        }

    elif search_type == "mmr":

        if fetch_k < top_k:
            raise ValueError(
                "fetch_k must be greater than or equal to top_k."
            )

        if not 0 <= lambda_mult <= 1:
            raise ValueError(
                "lambda_mult must be between 0 and 1."
            )

        search_kwargs = {
            "k": top_k,
            "fetch_k": fetch_k,
            "lambda_mult": lambda_mult
        }

    else:

        raise ValueError(
            f"Unsupported search type: {search_type}"
        )

    retriever = vector_store.as_retriever(
        search_type=search_type,
        search_kwargs=search_kwargs
    )

    return retriever
