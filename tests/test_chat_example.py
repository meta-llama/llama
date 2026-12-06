import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import example_chat_completion as example


class ChatExampleTest(unittest.TestCase):
    @patch.object(example.Llama, "build")
    def test_batch_sizes_and_output_order(self, build):
        for limit, expected in [(1, [1] * 6), (4, [4, 2]), (8, [6])]:
            with self.subTest(limit=limit):
                sizes = []
                replies = iter(range(6))

                def complete(batch, **kwargs):
                    sizes.append(len(batch))
                    return [
                        {"generation": {"role": "assistant", "content": str(next(replies))}}
                        for _ in batch
                    ]

                build.return_value.chat_completion.side_effect = complete
                output = io.StringIO()
                with redirect_stdout(output):
                    example.main("weights", "tokenizer", max_batch_size=limit)
                self.assertEqual(sizes, expected)
                lines = [s for s in output.getvalue().splitlines() if s.startswith("> ")]
                self.assertEqual(lines, [f"> Assistant: {i}" for i in range(6)])
