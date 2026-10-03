from hybrid.tokenization import embedding_tokenize, split_parts, tokenize


def test_split_parts_handles_camel_snake_and_digits() -> None:
    assert split_parts("AbortMultipartOnFail") == [
        "abort",
        "multipart",
        "on",
        "fail",
    ]
    assert split_parts("PRESIGN_TTL_SECONDS") == ["presign", "ttl", "seconds"]
    assert split_parts("SHA-256") == ["sha", "256"]
    assert split_parts("upload") == ["upload"]


def test_bm25_tokenizer_keeps_compound_and_subword_parts() -> None:
    assert tokenize("AbortMultipartOnFail") == [
        "abortmultipartonfail",
        "abort",
        "multipart",
        "on",
        "fail",
    ]
    assert tokenize("PRESIGN_TTL_SECONDS") == [
        "presign_ttl_seconds",
        "presign",
        "ttl",
        "seconds",
    ]
    assert tokenize("plain upload") == ["plain", "upload"]


def test_embedding_tokenizer_drops_stopwords_and_compounds() -> None:
    tokens = embedding_tokenize(
        "How do we handle AbortMultipartOnFail on a failed part?"
    )
    assert tokens == ["do", "handle", "abort", "multipart", "fail", "failed", "part"]
    assert "abortmultipartonfail" not in tokens
