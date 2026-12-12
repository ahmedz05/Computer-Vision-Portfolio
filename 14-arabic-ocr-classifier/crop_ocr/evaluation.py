
import torch

from crop_ocr.recognition import greedy_decode


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))

    for i, ref_char in enumerate(reference, start=1):
        current = [i]

        for j, hyp_char in enumerate(hypothesis, start=1):
            cost = 0 if ref_char == hyp_char else 1

            current.append(
                min(
                    current[j - 1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + cost,
                )
            )

        previous = current

    return previous[-1]


@torch.inference_mode()
def evaluate_model(model, loader, idx_to_char, device):
    was_training = model.training
    model.eval()

    total_char_errors = 0
    total_characters = 0
    total_word_errors = 0
    total_words = 0
    exact_matches = 0
    sample_count = 0

    try:
        for images, _, _, references in loader:
            images = images.to(device)

            logits = model(images)

            for prediction_logits, reference in zip(
                logits,
                references,
            ):
                prediction = greedy_decode(
                    prediction_logits,
                    idx_to_char,
                )

                total_char_errors += edit_distance(
                    reference,
                    prediction,
                )
                total_characters += len(reference)

                reference_words = reference.split()
                predicted_words = prediction.split()

                total_word_errors += edit_distance(
                    reference_words,
                    predicted_words,
                )
                total_words += len(reference_words)

                exact_matches += int(prediction == reference)
                sample_count += 1

    finally:
        model.train(was_training)

    return {
        "character_error_rate": (
            total_char_errors / max(total_characters, 1)
        ),
        "word_error_rate": (
            total_word_errors / max(total_words, 1)
        ),
        "exact_match_accuracy": (
            exact_matches / max(sample_count, 1)
        ),
        "samples": sample_count,
    }
