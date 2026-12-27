"""Check the license metadata and bundled notice of a built sdist and wheel."""
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
import sys
import tarfile
import zipfile


def check_metadata(metadata: bytes, notice: bytes, expected_notice: bytes) -> None:
    fields = BytesParser().parsebytes(metadata)
    declarations = fields.get_all("License", []) + fields.get_all("License-Expression", [])
    if set(declarations) != {"MIT"}:
        raise ValueError(f"Expected MIT distribution metadata, found {declarations!r}")
    for value in fields.get_all("Classifier", []):
        if value.startswith("License ::") and value != "License :: OSI Approved :: MIT License":
            raise ValueError(f"Contradictory license classifier: {value}")
    if notice != expected_notice or notice.splitlines()[:1] != [b"MIT License"]:
        raise ValueError("Bundled license differs from the checked-in MIT notice")


def main(dist: Path) -> None:
    expected = (Path(__file__).resolve().parents[1] / "LICENSE").read_bytes()
    wheel, = dist.glob("*.whl")
    sdist, = dist.glob("*.tar.gz")
    with zipfile.ZipFile(wheel) as archive:
        metadata, = (n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        prefix = metadata.rsplit("/", 1)[0]
        notice, = (n for n in archive.namelist() if n in (prefix + "/licenses/LICENSE", prefix + "/LICENSE"))
        check_metadata(archive.read(metadata), archive.read(notice), expected)
    with tarfile.open(sdist, "r:gz") as archive:
        metadata, = (m for m in archive.getmembers() if m.isfile()
                     and len(PurePosixPath(m.name).parts) == 2 and m.name.endswith("/PKG-INFO"))
        root = str(PurePosixPath(metadata.name).parent)
        with archive.extractfile(metadata) as meta, archive.extractfile(root + "/LICENSE") as notice:
            check_metadata(meta.read(), notice.read(), expected)
    print(f"Verified package metadata and unchanged license in {wheel.name} and {sdist.name}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
