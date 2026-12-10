import logging
import os

from pyGFOToolbox import GRACESHFile
from pyGFOToolbox.config import test_data_dir

here_dir = os.path.dirname(os.path.abspath(__file__))

# Get logger
logger = logging.getLogger()
logger.setLevel(logging.INFO)


def test_extract_file_description() -> None:
    filename = os.path.join(
        test_data_dir, "GRACE-FO CSR RL06.2", "GSM-2_2019213-2019243_GRFO_UTCSR_BB01_0602"
    )
    grace_file = GRACESHFile(filename)
    assert grace_file.centre == "CSR"
    assert grace_file.type == "GSM"
    assert grace_file.lmax == 96


def test_read_file_data():
    filename = os.path.join(
        test_data_dir, "GRACE-FO CSR RL06.2", "GSM-2_2019213-2019243_GRFO_UTCSR_BB01_0602"
    )
    grace_file = GRACESHFile(filename)
    data = grace_file.read_data()
    assert data.shape == (4750, 2)


if __name__ == "__main__":
    test_extract_file_description()
    test_read_file_data()
