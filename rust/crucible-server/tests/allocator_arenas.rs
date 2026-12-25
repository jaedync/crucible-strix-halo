//! The arena limit of the server. Runs in its own process: the limit is global, and glibc never gives an arena back.
#![cfg(all(target_os = "linux", target_env = "gnu"))]
use crucible_server::listener::{configure_server_allocator, SERVER_ARENAS};
use std::sync::Barrier;

fn arenas() -> usize {
    let (mut data, mut len) = (std::ptr::null_mut::<libc::c_char>(), 0_usize);
    // SAFETY: `open_memstream` owns `data` until `fclose`; glibc writes a NUL-terminated XML text of `len` bytes.
    unsafe {
        let out = libc::open_memstream(&mut data, &mut len);
        assert!(!out.is_null());
        assert_eq!(libc::malloc_info(0, out), 0);
        libc::fclose(out);
        let text = String::from_utf8_lossy(std::slice::from_raw_parts(data.cast::<u8>(), len)).into_owned();
        libc::free(data.cast());
        text.matches("<heap nr=").count()
    }
}

#[test]
fn threads_share_a_fixed_number_of_arenas() {
    // SAFETY: `dlsym` probes only whether ASan, which replaces malloc, is loaded.
    let asan = !unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"__asan_init".as_ptr()) }.is_null();
    let set = |name| std::env::var_os(name).is_some_and(|v| !v.is_empty());
    if asan || set("MALLOC_ARENA_MAX") || set("GLIBC_TUNABLES") {
        eprintln!("SKIP: the allocator or its limit comes from the environment");
        return;
    }
    configure_server_allocator();
    // More connections and workers at the same time than arenas, on any number of cores.
    let threads = SERVER_ARENAS * 8;
    let all = Barrier::new(threads);
    std::thread::scope(|scope| {
        for i in 0..threads {
            let all = &all;
            scope.spawn(move || {
                let held = vec![i as u8; 4096];
                all.wait();
                drop(std::hint::black_box(held));
            });
        }
    });
    assert_eq!(arenas(), SERVER_ARENAS);
}
