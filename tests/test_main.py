import io
import unittest
from unittest.mock import patch

from main import greet, prompt_and_greet


class MainTests(unittest.TestCase):
    def test_greet_returns_hello_message(self) -> None:
        self.assertEqual(greet("Alice"), "Hello, Alice")

    def test_prompt_and_greet_reads_input_and_prints_message(self) -> None:
        with patch("builtins.input", return_value="Bob"), patch(
            "sys.stdout", new_callable=io.StringIO
        ) as fake_stdout:
            message = prompt_and_greet()

        self.assertEqual(message, "Hello, Bob")
        self.assertEqual(fake_stdout.getvalue().strip(), "Hello, Bob")


if __name__ == "__main__":
    unittest.main()
