import pytest

from oblivlib.dependency import FreecursiveOramConfig
from oblivlib.oram import FreecursiveOram


@pytest.mark.parametrize("num_ic", [4, 5])
def test_a_reset_and_the_update_inside_it_look_alike_for_every_key_of_a_block(recorded_client, num_ic):
    client, recorder = recorded_client()
    oram = FreecursiveOram(
        FreecursiveOramConfig(
            num_data=4096, data_size=8, client=client, num_ic=num_ic, reset_prob=1.0, prf_key=bytes(32)
        )
    )
    oram.init_server_storage()

    shapes: set[tuple[int, tuple[int, ...]]] = set()
    for key in range(num_ic):
        client.flush()
        before = len(recorder.batches)

        def change(value: bytes, start: int = before) -> tuple[bytes, int]:
            return value, len(recorder.batches) - start

        rounds_before_change = oram.update(key, change)
        widths = [
            len(read.leaves) for batch in recorder.batches[before:] for read in batch.reads if read.label == oram.name
        ]
        shapes.add((rounds_before_change, tuple(widths)))
    assert len(shapes) == 1, shapes
