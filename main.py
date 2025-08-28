def main():
    # 将命令行入口委托给包内CLI
    from sp.cli.app import main as cli_main
    cli_main()

if __name__ == "__main__":
    main()
