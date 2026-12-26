#import <Foundation/Foundation.h>
#include <Python.h>

// Load only the interpreter and packages inside this app, even from a shell.
int main(int argc, char **argv) {
    @autoreleasepool {
        NSBundle *bundle = NSBundle.mainBundle;
        NSString *home = [bundle.resourcePath stringByAppendingPathComponent:@"runtime"];
        PyPreConfig pre;
        PyPreConfig_InitIsolatedConfig(&pre);
        pre.utf8_mode = 1;
        PyStatus status = Py_PreInitialize(&pre);
        if (PyStatus_Exception(status)) Py_ExitStatusException(status);
        PyConfig config;
        PyConfig_InitIsolatedConfig(&config);
        config.write_bytecode = 0;
        config.parse_argv = 0;
        status = PyConfig_SetBytesString(&config, &config.home, home.fileSystemRepresentation);
        if (!PyStatus_Exception(status))
            status = PyConfig_SetBytesString(&config, &config.executable, bundle.executablePath.fileSystemRepresentation);
        if (!PyStatus_Exception(status))
            status = PyConfig_SetBytesArgv(&config, argc, argv);
        if (!PyStatus_Exception(status))
            status = PyConfig_SetString(&config, &config.run_module, L"dictate.desktop");
        if (!PyStatus_Exception(status)) status = Py_InitializeFromConfig(&config);
        PyConfig_Clear(&config);
        if (PyStatus_Exception(status)) Py_ExitStatusException(status);
    }
    return Py_RunMain();
}
