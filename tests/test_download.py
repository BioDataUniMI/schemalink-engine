import production_server


def test_only_the_listed_files_can_be_downloaded(tmp_path, monkeypatch):
    (tmp_path / "output" / "nested").mkdir(parents=True)
    (tmp_path / "output" / "result.json").write_text("{}")
    (tmp_path / "output" / "nested" / "x.json").write_text("{}")
    (tmp_path / "secret.txt").write_text("secret")
    (tmp_path / "output" / "link.json").symlink_to(tmp_path / "secret.txt")
    monkeypatch.chdir(tmp_path)
    client = production_server.app.test_client()

    assert [f["filename"] for f in client.get("/engine/api/files").get_json()["files"]
            if client.get(f"/engine/api/download/{f['path']}").status_code == 200] == ["result.json"]
    for path in ("secret.txt", "output/../secret.txt", "../../../../../../etc/hostname",
                 "%2e%2e/%2e%2e/etc/hostname", "output/link.json", "output/nested/x.json", "output"):
        assert client.get(f"/engine/api/download/{path}").status_code == 404, path
