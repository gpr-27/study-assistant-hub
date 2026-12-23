"""Tests for MongoDB-backed persistence of uploaded PDFs.

On a host without a persistent disk (e.g. Render's free tier) the documents/ dir is
ephemeral, so PDFs added via "Add a Subject" are also stored in MongoDB and re-hydrated
on demand. Persistence is OFF in the test environment (see backend/tests/__init__.py), so:

  * the db helpers are exercised directly (graceful no-op when persistence is off), and
  * the on-disk hydration is a pure filesystem test in a temp dir — no real database, no
    network, no embedding model.
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend.rag import documents
from backend.services import subjects as subjects_service
from backend.storage import db

_PDF_BYTES = b"%PDF-1.4\n%minimal fake pdf body\n"


class StoreUploadedPdfNoPersistenceTests(unittest.TestCase):
    """With persistence off, the store helper degrades to a safe no-op."""

    def test_store_returns_false_when_persistence_disabled(self):
        # MONGODB_URI is "" in tests, so _gridfs() -> None and the store is a no-op.
        self.assertFalse(db.store_uploaded_pdf("Algorithms", "Lec-1.pdf", _PDF_BYTES))


class HydrateUserSubjectDiskTests(unittest.TestCase):
    """The on-disk re-hydration of a user's subject from MongoDB (pure filesystem behaviour)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.docs = Path(self._tmp.name) / "documents"
        self.docs.mkdir()
        self.target = self.docs / "user__u1__Algorithms"

    def tearDown(self):
        self._tmp.cleanup()

    def test_is_idempotent_does_not_clobber_existing(self):
        self.target.mkdir()
        seeded = self.target / "Lec-1.pdf"
        seeded.write_bytes(b"%PDF-1.4 original\n")
        with mock.patch.object(db, "fetch_uploaded_pdfs", return_value=[("Lec-1.pdf", _PDF_BYTES)]):
            self.assertTrue(documents._hydrate_user_subject("u1", "Algorithms", self.target))
        self.assertEqual(seeded.read_bytes(), b"%PDF-1.4 original\n")

    def test_rejects_unsafe_names_without_writing(self):
        with mock.patch.object(db, "fetch_uploaded_pdfs", return_value=[("../../escape.pdf", _PDF_BYTES)]):
            self.assertFalse(documents._hydrate_user_subject("u1", "Algorithms", self.target))
        # Nothing should have been written, inside or outside the documents dir.
        self.assertEqual(list(Path(self._tmp.name).rglob("*.pdf")), [])


class AddSubjectStoresToDbTests(unittest.TestCase):
    """Adding a subject mirrors each saved PDF into MongoDB (best-effort)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.docs = Path(self._tmp.name)
        # save_pdf writes via documents.DOCUMENTS_DIR; patch it to a temp dir.
        self._patch = mock.patch.object(documents, "DOCUMENTS_DIR", self.docs)
        self._patch.start()

    def tearDown(self):
        self._patch.stop()
        self._tmp.cleanup()

    def test_add_subject_calls_store_with_stored_name(self):
        # Stub the embedding build (no model/network) and capture the DB writes.
        # (_PDF_BYTES is a fake body, so PDF validation is stubbed; uploads are always owner-scoped.)
        with mock.patch.object(subjects_service, "inspect_pdf", return_value=1), \
             mock.patch.object(subjects_service.vector_store, "build_subject_index", return_value=7), \
             mock.patch.object(subjects_service.vector_store, "index_status",
                               return_value={"n_chunks": 7, "n_embedded": 7, "complete": True}), \
             mock.patch.object(db, "store_uploaded_pdf", return_value=True) as store:
            result = subjects_service.add_subject("Algorithms", [("Lec-1.pdf", _PDF_BYTES)], "u1")
        self.assertEqual(result.chunk_count, 7)
        self.assertEqual(result.saved_pdfs, ["Lec-1.pdf"])
        store.assert_called_once_with("Algorithms", "Lec-1.pdf", _PDF_BYTES, "u1")
        self.assertTrue((self.docs / "user__u1__Algorithms" / "Lec-1.pdf").is_file())


class IndexBlobNoPersistenceTests(unittest.TestCase):
    """Retrieval-index storage is owner-scoped and a safe no-op without MongoDB."""

    def test_all_index_helpers_degrade_gracefully_when_off(self):
        self.assertFalse(db.store_index_blob("user__u1__N", "u1", "N", "v1", b"zip"))
        self.assertIsNone(db.load_index_blob("user__u1__N", "u1"))
        self.assertEqual(db.index_version_state("user__u1__N", "u1"), (False, None))
        self.assertEqual(db.list_user_subjects("u1"), [])
        self.assertEqual(db.fetch_uploaded_pdfs("u1", "N"), [])
        self.assertEqual(db.delete_index_blob("user__u1__N", "u1"), 0)

    def test_ownerless_calls_never_touch_storage(self):
        with mock.patch.object(db, "_index_gridfs") as fs, mock.patch.object(db, "_gridfs") as fs2:
            self.assertFalse(db.store_index_blob("k", None, "N", "v", b"x"))
            self.assertIsNone(db.load_index_blob("k", None))
            self.assertEqual(db.fetch_uploaded_pdfs(None, "N"), [])
            self.assertEqual(db.list_user_subjects(None), [])
        fs.assert_not_called()
        fs2.assert_not_called()

    def test_store_filters_by_owner_and_replaces_old_versions(self):
        fake = mock.MagicMock()
        fake.put.return_value = "new-id"
        old = mock.MagicMock(_id="old-id")
        fake.find.return_value = [old]
        with mock.patch.object(db, "_index_gridfs", return_value=fake):
            self.assertTrue(db.store_index_blob("user__u1__N", "u1", "N", "v2", b"zip"))
            fake.find.return_value = []
            fake.find_one.return_value = None
            db.load_index_blob("user__u1__N", "u2")
        fake.delete.assert_called_once_with("old-id")
        self.assertEqual(fake.find.call_args.args[0]["owner"], "u1")
        self.assertEqual(fake.find_one.call_args.args[0], {"subject_key": "user__u1__N", "owner": "u2"})


if __name__ == "__main__":
    unittest.main()
