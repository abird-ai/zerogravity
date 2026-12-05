//! A real editor child. The launcher adapts the single draft argv to libtest's filter.
use std::{
    env, fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};
#[cfg(windows)]
use zerogravity_core::windows_filesystem as native;

pub(super) fn launcher(root: &Path) -> PathBuf {
    #[cfg(unix)]
    let (name, script) = (
        "test editor",
        "#!/bin/sh\n[ \"$#\" = 1 ] || exit 64\nexport ZG_TEST_EDITOR_DRAFT=\"$1\"\nexec \"$ZG_TEST_EDITOR_EXE\" --exact external_editor_transaction --nocapture\n",
    );
    #[cfg(windows)]
    let (name, script) = (
        "test editor.cmd",
        "@echo off\r\nsetlocal DisableDelayedExpansion\r\nif \"%~1\"==\"\" exit /b 64\r\nif not \"%~2\"==\"\" exit /b 64\r\nset \"ZG_TEST_EDITOR_DRAFT=%~1\"\r\n\"%ZG_TEST_EDITOR_EXE%\" --exact external_editor_transaction --nocapture\r\nexit /b %errorlevel%\r\n",
    );
    let path = root.join(name);
    fs::write(&path, script).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
    }
    path
}

pub(super) fn read_private(path: &Path) -> Vec<u8> {
    let mut file = fs::File::open(path).unwrap();
    #[cfg(windows)]
    native::PrivateOwner::current()
        .unwrap()
        .require_private(&file)
        .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o600);
    }
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).unwrap();
    bytes
}

pub(super) fn edit(draft: &Path) {
    let scratch = PathBuf::from(env::var_os("TMPDIR").unwrap());
    let parent = draft.parent().unwrap();
    #[cfg(unix)]
    assert_eq!(parent, scratch);
    #[cfg(windows)]
    let directory = {
        assert_eq!(parent.parent(), Some(scratch.as_path()));
        let base = native::open_pinned_directory(&scratch).unwrap();
        let name = parent.file_name().unwrap();
        // The editor can replace a child, not move its private parent. Even an
        // opener that shares everything must not get DELETE on the directory.
        let busy = native::open_child(
            &base,
            name,
            native::OpenKind::Directory,
            native::Access::Delete,
            None,
            false,
        )
        .expect_err("editor directory is not pinned");
        assert_eq!(
            busy.raw_os_error(),
            Some(windows_sys::Win32::Foundation::ERROR_SHARING_VIOLATION as i32)
        );
        // A pathname rename may open its target parent without sharing DELETE.
        let directory = native::open_pinned(
            &base,
            name,
            native::OpenKind::Directory,
            native::Access::ReadWrite,
            None,
            false,
        )
        .unwrap();
        native::PrivateOwner::current()
            .unwrap()
            .require_private(&directory)
            .unwrap();
        directory
    };
    assert_eq!(draft.extension().unwrap(), "yaml");
    let source = env::var_os("ZG_TEST_EDITOR_SOURCE").unwrap();
    assert_eq!(read_private(draft), fs::read(source).unwrap());
    let bytes = env::var("ZG_TEST_EDITOR_BYTES").unwrap();
    let action = env::var("ZG_TEST_EDITOR_ACTION").unwrap();
    if matches!(action.as_str(), "replace" | "inherited") {
        let replacement = draft.with_extension("new");
        #[cfg(windows)]
        let mut file = if action == "inherited" {
            let file = fs::File::create_new(&replacement).unwrap();
            let owner = native::PrivateOwner::current().unwrap();
            assert_eq!(
                owner.require_private(&file).unwrap_err().kind(),
                std::io::ErrorKind::PermissionDenied
            );
            file
        } else {
            native::create_private_file(&directory, replacement.file_name().unwrap()).unwrap()
        };
        #[cfg(unix)]
        let mut file = {
            use std::os::unix::fs::OpenOptionsExt;
            fs::File::options()
                .create_new(true)
                .write(true)
                .mode(0o600)
                .open(&replacement)
                .unwrap()
        };
        file.write_all(bytes.as_bytes()).unwrap();
        drop(file);
        #[cfg(windows)]
        drop(directory);
        fs::rename(replacement, draft).unwrap();
    } else {
        fs::write(draft, bytes).unwrap();
    }
    eprintln!("fixture finished edit");
    if action == "cancel" {
        std::process::exit(23);
    }
}
