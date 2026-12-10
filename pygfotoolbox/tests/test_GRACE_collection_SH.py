import datetime
import logging
import os

from pyGFOToolbox import GRACECollectionSH
from pyGFOToolbox.config import test_data_dir

here_dir = os.path.dirname(os.path.abspath(__file__))

# Get logger
logger = logging.getLogger()
logger.setLevel(logging.INFO)


def test_read_gracefo_collection():
    gfo_csr = GRACECollectionSH()
    gfo_csr.from_grace_sh_files(os.path.join(test_data_dir, "GRACE-FO CSR RL06.2"))
    assert gfo_csr.missions == ["GRACE-FO"]
    assert gfo_csr.centers == ["CSR"]
    assert gfo_csr.releases == ["CSR RL06.2"]
    assert min(gfo_csr.date) == datetime.date(2018, 6, 15)
    assert max(gfo_csr.date) == datetime.date(2024, 2, 15)
    # Keep the off-centre 2018-10-22 through 2018-11-09 solution excluded:
    # its October 31 midpoint is outside the day 9–21 normalization window.
    assert len(gfo_csr.date) == 66
    assert datetime.date(2018, 10, 15) not in gfo_csr.date
    assert datetime.date(2018, 10, 31) not in gfo_csr.date
    assert datetime.date(2018, 10, 15) in gfo_csr.missing_date
    assert gfo_csr.lmin == 2
    assert gfo_csr.lmax == 96
    assert gfo_csr.type == "GSM"


if __name__ == "__main__":
    test_read_gracefo_collection()
