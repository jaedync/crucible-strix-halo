fn main() -> std::io::Result<()> {
    crucible_server::sched::pd::producer(std::env::args_os().skip(1).collect())
}
